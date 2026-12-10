"""Non-deep baselines.

* ``glr_scores``          - classic two-window Gaussian generalised likelihood
                            ratio (mean + variance change). No learning.
* ``LinearGaussianModel`` - a *linear* conditional generative model
                            p(future | context) = N(W ctx + b, Sigma).
                            Same scoring pipeline as the deep models, so it is
                            the honest ablation: does a deep generative model
                            beat a linear-Gaussian one?
"""
from __future__ import annotations

import numpy as np


def glr_scores(x: np.ndarray, w: int = 40):
    """Gaussian GLR statistic comparing [t-w, t) against [t, t+w).

    Returns ``(t, score)``; higher score = stronger evidence of a change at t.
    """
    T = len(x)
    ts = np.arange(w, T - w + 1)
    s = np.empty(len(ts))
    eps = 1e-6
    for i, t in enumerate(ts):
        a, b = x[t - w:t], x[t:t + w]
        ab = x[t - w:t + w]
        va, vb, vab = a.var() + eps, b.var() + eps, ab.var() + eps
        s[i] = 0.5 * (2 * w * np.log(vab) - w * np.log(va) - w * np.log(vb))
    return ts, s


class LinearGaussianModel:
    """Ridge regression from context to future with a full residual covariance."""

    def __init__(self, ridge: float = 1e-2):
        self.ridge = ridge

    def fit(self, ctx: np.ndarray, fut: np.ndarray):
        X = np.hstack([ctx, np.ones((len(ctx), 1))])
        A = X.T @ X + self.ridge * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ fut)
        R = fut - X @ self.W
        self.Sigma = np.cov(R, rowvar=False) + 1e-6 * np.eye(fut.shape[1])
        self._L = np.linalg.cholesky(self.Sigma)
        self._logdet = 2 * np.log(np.diag(self._L)).sum()
        return self

    def mean(self, ctx):
        return np.hstack([ctx, np.ones((len(ctx), 1))]) @ self.W

    def nll(self, ctx, fut):
        """Negative log-likelihood of each future window (nats)."""
        r = fut - self.mean(ctx)
        z = np.linalg.solve(self._L, r.T).T
        H = fut.shape[1]
        return 0.5 * ((z ** 2).sum(1) + self._logdet + H * np.log(2 * np.pi))

    def sample(self, ctx, n_samples: int, rng=None):
        rng = np.random.default_rng(rng)
        m = self.mean(ctx)  # (N, H)
        e = rng.standard_normal((len(ctx), n_samples, m.shape[1])) @ self._L.T
        return m[:, None, :] + e  # (N, S, H)


def local_ar_nll(ctx: np.ndarray, fut: np.ndarray, p: int = 4, ridge: float = 1e-2) -> np.ndarray:
    """Adaptive classical baseline: fit AR(p) on *each* context window by
    least squares, then score the future with the chain rule
    p(f_1..f_H | ctx) = prod_h N(f_h | AR prediction from observed past, s^2).

    Returns the per-step NLL (nats / step) for each window, shape (N,).
    """
    N, C = ctx.shape
    H = fut.shape[1]
    out = np.empty(N)
    for i in range(N):
        m = ctx[i].mean()
        full = np.concatenate([ctx[i], fut[i]]) - m
        x = full[:C]
        X = np.stack([x[p - k - 1:C - k - 1] for k in range(p)], 1)
        X = np.hstack([X, np.ones((len(X), 1))])
        y = x[p:]
        w = np.linalg.solve(X.T @ X + ridge * np.eye(p + 1), X.T @ y)
        s2 = max(float(((y - X @ w) ** 2).mean()), 1e-4)
        nll = 0.0
        for h in range(H):
            t = C + h
            lags = full[t - p:t][::-1]
            r = full[t] - (lags @ w[:p] + w[p])
            nll += 0.5 * (r * r / s2 + np.log(2 * np.pi * s2))
        out[i] = nll / H
    return out
