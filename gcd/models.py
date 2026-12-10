"""Conditional deep generative models of p(future window | context window).

* ``ConditionalRealNVP`` - normalizing flow with affine coupling layers and a
  context-conditioned Gaussian base. Gives an *exact* log-likelihood, so the
  change score is the negative log-likelihood of what actually happened.
* ``ConditionalFlowMatching`` - continuous-time flow trained with (rectified)
  flow matching; sampled by integrating the learned velocity field. It has no
  cheap exact likelihood, so its change score is the *energy score* of the
  observed future against model samples (a proper scoring rule).

Both work in context-normalised coordinates (see ``gcd.normalize``).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def mlp(d_in: int, d_hidden: int, d_out: int, n_layers: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, d_hidden), nn.GELU()]
        d = d_hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class ContextEncoder(nn.Module):
    """1-D conv features + MLP -> context embedding h."""

    def __init__(self, context: int, d_emb: int = 64, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, 5, padding=2), nn.GELU(),
            nn.Conv1d(channels, channels, 5, padding=2, stride=2), nn.GELU(),
        )
        n_conv = channels * ((context + 1) // 2)
        self.head = mlp(n_conv + context, 128, d_emb)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:  # (B, C) -> (B, d_emb)
        f = self.conv(ctx[:, None, :]).flatten(1)
        return self.head(torch.cat([f, ctx], -1))


# --------------------------------------------------------------------------- #
# Normalizing flow
# --------------------------------------------------------------------------- #
class AffineCoupling(nn.Module):
    """x_B -> x_B * exp(s(x_A, h)) + t(x_A, h); x_A unchanged (A = mask==1)."""

    def __init__(self, dim: int, mask: torch.Tensor, d_cond: int, hidden: int = 128):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.net = mlp(dim + d_cond, hidden, 2 * dim)
        nn.init.zeros_(self.net[-1].weight)  # start as identity
        nn.init.zeros_(self.net[-1].bias)

    def _st(self, xa: torch.Tensor, h: torch.Tensor):
        s, t = self.net(torch.cat([xa, h], -1)).chunk(2, -1)
        inv = 1.0 - self.mask
        return torch.tanh(s) * inv, t * inv  # tanh keeps scales bounded

    def forward(self, x, h):  # data -> latent
        xa = x * self.mask
        s, t = self._st(xa, h)
        z = xa + (1.0 - self.mask) * (x * torch.exp(s) + t)
        return z, s.sum(-1)

    def inverse(self, z, h):  # latent -> data
        za = z * self.mask
        s, t = self._st(za, h)
        x = za + (1.0 - self.mask) * ((z - t) * torch.exp(-s))
        return x


def _masks(dim: int, n_layers: int) -> list[torch.Tensor]:
    idx = torch.arange(dim)
    base = [(idx % 2 == 0), (idx % 2 == 1), (idx < dim // 2), (idx >= dim // 2)]
    return [base[i % 4] for i in range(n_layers)]


class ConditionalRealNVP(nn.Module):
    def __init__(self, context: int, horizon: int, n_layers: int = 8, d_emb: int = 64, hidden: int = 128):
        super().__init__()
        self.horizon = horizon
        self.encoder = ContextEncoder(context, d_emb)
        self.base = mlp(d_emb, hidden, 2 * horizon)  # conditional Gaussian base
        self.layers = nn.ModuleList(AffineCoupling(horizon, m, d_emb, hidden) for m in _masks(horizon, n_layers))

    def _base(self, h):
        mu, log_sig = self.base(h).chunk(2, -1)
        return mu, log_sig.clamp(-5, 3)

    def log_prob(self, fut: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.encoder(ctx)
        z, logdet = fut, torch.zeros(len(fut), device=fut.device)
        for layer in self.layers:
            z, ld = layer(z, h)
            logdet = logdet + ld
        mu, log_sig = self._base(h)
        e = (z - mu) * torch.exp(-log_sig)
        log_base = (-0.5 * e ** 2 - log_sig - 0.5 * math.log(2 * math.pi)).sum(-1)
        return log_base + logdet

    def loss(self, fut, ctx):
        return -self.log_prob(fut, ctx).mean() / self.horizon

    @torch.no_grad()
    def sample(self, ctx: torch.Tensor, n: int) -> torch.Tensor:  # -> (B, n, H)
        h = self.encoder(ctx).repeat_interleave(n, 0)
        mu, log_sig = self._base(h)
        z = mu + torch.exp(log_sig) * torch.randn_like(mu)
        for layer in reversed(self.layers):
            z = layer.inverse(z, h)
        return z.view(len(ctx), n, self.horizon)


# --------------------------------------------------------------------------- #
# Flow matching
# --------------------------------------------------------------------------- #
def time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    freqs = torch.exp(torch.linspace(0, math.log(1000.0), dim // 2, device=t.device))
    a = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class ConditionalFlowMatching(nn.Module):
    """Linear-interpolation (rectified) flow matching, conditioned on context.

    Train: x_t = (1 - t) x0 + t x1,  x0 ~ N(0, I),  regress v(x_t, t, h) on x1 - x0.
    Sample: integrate dx/dt = v(x, t, h) from t=0 to 1 (Euler).
    """

    def __init__(self, context: int, horizon: int, d_emb: int = 64, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.horizon, self.t_dim = horizon, t_dim
        self.encoder = ContextEncoder(context, d_emb)
        self.vel = mlp(horizon + t_dim + d_emb, hidden, horizon, n_layers=3)

    def velocity(self, x, t, h):
        return self.vel(torch.cat([x, time_embedding(t, self.t_dim), h], -1))

    def loss(self, fut, ctx):
        h = self.encoder(ctx)
        x0 = torch.randn_like(fut)
        t = torch.rand(len(fut), device=fut.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * fut
        return ((self.velocity(xt, t, h) - (fut - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, ctx: torch.Tensor, n: int, steps: int = 32) -> torch.Tensor:
        h = self.encoder(ctx).repeat_interleave(n, 0)
        x = torch.randn(len(h), self.horizon, device=h.device)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((len(x),), k * dt, device=x.device)
            x = x + dt * self.velocity(x, t, h)
        return x.view(len(ctx), n, self.horizon)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")  # MPS works too, but CPU is reproducible and fast enough here


def train(
    model: nn.Module,
    ctx: np.ndarray,
    fut: np.ndarray,
    epochs: int = 60,
    batch: int = 256,
    lr: float = 1e-3,
    val_frac: float = 0.1,
    patience: int = 8,
    device: str = "auto",
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Minibatch AdamW with cosine LR, early stopping on validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = pick_device(device)
    model.to(dev)
    idx = rng.permutation(len(ctx))
    n_val = int(len(idx) * val_frac)
    va, tr = idx[:n_val], idx[n_val:]
    C = torch.tensor(ctx, dtype=torch.float32, device=dev)
    F = torch.tensor(fut, dtype=torch.float32, device=dev)
    va_t = torch.tensor(va, dtype=torch.long, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.tensor(rng.permutation(tr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = model.loss(F[b], C[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            # fixed noise for a comparable flow-matching val loss, without
            # disturbing the training RNG stream
            state = torch.get_rng_state()
            torch.manual_seed(seed + 1)
            vl = 0.0
            for i in range(0, len(va_t), 1024):
                b = va_t[i:i + 1024]
                vl += model.loss(F[b], C[b]).item() * len(b)
            vl /= len(va_t)
            torch.set_rng_state(state)
        hist.append({"epoch": ep, "train": tot / len(tr), "val": vl})
        if verbose:
            print(f"  epoch {ep:3d}  train {tot / len(tr):.4f}  val {vl:.4f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"best_val": best, "history": hist, "device": str(dev)}
