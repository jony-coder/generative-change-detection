"""Per-window context normalisation (a.k.a. reversible instance norm).

Each (context, future) pair is shifted and scaled by the *context's* mean and
standard deviation. Models then learn the shape of the dynamics rather than
the absolute level, and a level/scale shift in the future still shows up as a
surprise because it is measured in units of the context.

Densities transform with a Jacobian term: log p(fut) = log p(z) - H*log(s).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-3


def normalize(ctx: np.ndarray, fut: np.ndarray | None = None):
    m = ctx.mean(1, keepdims=True)
    s = ctx.std(1, keepdims=True) + EPS
    zc = (ctx - m) / s
    zf = None if fut is None else (fut - m) / s
    return zc, zf, m, s


def denormalize(z: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Map normalised samples (N, S, H) or (N, H) back to data units."""
    if z.ndim == 3:
        return z * s[:, :, None] + m[:, :, None]
    return z * s + m


def nll_jacobian(s: np.ndarray, horizon: int) -> np.ndarray:
    """Term to *add* to an NLL computed in normalised space, shape (N,)."""
    return horizon * np.log(s[:, 0])
