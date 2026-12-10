"""One interface for every detector, so all models share the same pipeline.

A scorer has
    fit(train_dataset)            -> self
    score(x)                      -> (t, s)   per-time surprise, higher = change
    sample(ctx, n) [optional]     -> (N, n, H) predictive samples in data units

``score`` values are *per horizon step* so they are comparable across H.
"""
from __future__ import annotations

import numpy as np

from .baselines import LinearGaussianModel, glr_scores, local_ar_nll
from .data import training_windows, windows
from .metrics import energy_score
from .normalize import denormalize, nll_jacobian, normalize


class GLRScorer:
    name = "GLR (two-window Gaussian)"
    can_sample = False

    def __init__(self, w: int = 40):
        self.w = w

    def fit(self, dataset):
        return self

    def score(self, x):
        return glr_scores(x, self.w)


class LocalARScorer:
    name = "Local AR(4) (refit per window)"
    can_sample = False

    def __init__(self, context: int, horizon: int, p: int = 4):
        self.C, self.H, self.p = context, horizon, p

    def fit(self, dataset):
        return self

    def score(self, x):
        c, f, t = windows(x, self.C, self.H)
        return t, local_ar_nll(c, f, self.p)


class LinearGaussianScorer:
    name = "Linear-Gaussian (learned)"
    can_sample = True

    def __init__(self, context: int, horizon: int):
        self.C, self.H = context, horizon

    def fit(self, dataset):
        zc, zf, _, _ = normalize(*training_windows(dataset, self.C, self.H))
        self.m = LinearGaussianModel().fit(zc, zf)
        return self

    def score(self, x):
        c, f, t = windows(x, self.C, self.H)
        zc, zf, _, s = normalize(c, f)
        return t, (self.m.nll(zc, zf) + nll_jacobian(s, self.H)) / self.H

    def sample(self, ctx, n, seed=0):
        zc, _, m, s = normalize(ctx)
        return denormalize(self.m.sample(zc, n, seed), m, s)


class _TorchScorer:
    """Shared plumbing for the PyTorch generative models."""

    can_sample = True
    batch = 2048

    def __init__(self, context, horizon, epochs=60, device="auto", seed=0, verbose=True, **model_kw):
        self.C, self.H = context, horizon
        self.epochs, self.device, self.seed, self.verbose = epochs, device, seed, verbose
        self.model_kw = model_kw

    def fit(self, dataset):
        from .models import train

        zc, zf, _, _ = normalize(*training_windows(dataset, self.C, self.H))
        self.model = self._build()
        self.train_info = train(self.model, zc, zf, epochs=self.epochs, device=self.device,
                                seed=self.seed, verbose=self.verbose)
        return self

    def _tensor(self, a):
        import torch

        dev = next(self.model.parameters()).device
        return torch.tensor(a, dtype=torch.float32, device=dev)

    def sample_normalized(self, zc, n):
        import torch

        torch.manual_seed(self.seed)
        out = [self.model.sample(self._tensor(zc[i:i + self.batch // max(n // 8, 1)]), n).cpu().numpy()
               for i in range(0, len(zc), self.batch // max(n // 8, 1))]
        return np.concatenate(out)

    def sample(self, ctx, n, seed=0):
        zc, _, m, s = normalize(ctx)
        return denormalize(self.sample_normalized(zc, n), m, s)


class FlowScorer(_TorchScorer):
    """Exact negative log-likelihood under a conditional RealNVP."""

    name = "Normalizing flow (RealNVP)"

    def _build(self):
        from .models import ConditionalRealNVP

        return ConditionalRealNVP(self.C, self.H, **self.model_kw)

    def score(self, x):
        import torch

        c, f, t = windows(x, self.C, self.H)
        zc, zf, _, s = normalize(c, f)
        with torch.no_grad():
            lp = np.concatenate([
                self.model.log_prob(self._tensor(zf[i:i + self.batch]), self._tensor(zc[i:i + self.batch])).cpu().numpy()
                for i in range(0, len(zc), self.batch)
            ])
        return t, (-lp + nll_jacobian(s, self.H)) / self.H


class FlowMatchingScorer(_TorchScorer):
    """Likelihood-free score: energy score of the observed future vs samples."""

    name = "Flow matching (energy score)"

    def __init__(self, *a, n_score_samples: int = 32, score_stride: int = 2, **kw):
        super().__init__(*a, **kw)
        self.n_score_samples, self.score_stride = n_score_samples, score_stride

    def _build(self):
        from .models import ConditionalFlowMatching

        return ConditionalFlowMatching(self.C, self.H, **self.model_kw)

    def score(self, x):
        c, f, t = windows(x, self.C, self.H, stride=self.score_stride)
        zc, zf, _, s = normalize(c, f)
        samp = self.sample_normalized(zc, self.n_score_samples)
        es = energy_score(samp, zf) / np.sqrt(self.H)
        # put back on a per-step grid so smoothing / peak picking match other models
        t_full = np.arange(t[0], t[-1] + 1)
        return t_full, np.interp(t_full, t, es)


REGISTRY = {
    "glr": lambda C, H, **kw: GLRScorer(),
    "localar": lambda C, H, **kw: LocalARScorer(C, H),
    "lingauss": lambda C, H, **kw: LinearGaussianScorer(C, H),
    "flow": lambda C, H, **kw: FlowScorer(C, H, **kw),
    "fm": lambda C, H, **kw: FlowMatchingScorer(C, H, **kw),
}
