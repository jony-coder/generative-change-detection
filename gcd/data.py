"""Synthetic regime-switching time series with known change points.

Two families:
  * ``ar``         - AR(2) processes whose mean, noise level and coefficients
                     change between regimes.
  * ``oscillator`` - a stochastically forced damped harmonic oscillator
                     (x'' + 2*zeta*omega*x' + omega^2 x = sigma*dW) whose
                     natural frequency / damping change between regimes.
                     This is the "physics" setting: the generative model has
                     to learn the dynamics of a known physical system.

Every generator returns ``(x, cps)`` where ``x`` is a 1-D float array and
``cps`` is a sorted array of change-point indices (first index of each new
regime).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Regime parameter samplers
# --------------------------------------------------------------------------- #
def _sample_ar_params(rng: np.random.Generator) -> dict:
    # Sample stable AR(2) coefficients via roots inside the unit circle.
    r = rng.uniform(0.2, 0.9)
    theta = rng.uniform(0.0, np.pi)
    a1, a2 = 2 * r * np.cos(theta), -(r ** 2)
    return {
        "mu": rng.uniform(-1.5, 1.5),
        "sigma": rng.uniform(0.2, 0.8),
        "a1": a1,
        "a2": a2,
    }


def _sample_osc_params(rng: np.random.Generator) -> dict:
    return {
        "omega": rng.uniform(0.15, 0.6),   # rad / step
        "zeta": rng.uniform(0.02, 0.3),    # damping ratio
        "sigma": rng.uniform(0.05, 0.15),  # forcing noise
    }


def _distinct(new: dict, old: dict | None, keys, min_rel: float) -> bool:
    """Require at least one parameter to change by ``min_rel`` (relative)."""
    if old is None:
        return True
    for k in keys:
        scale = max(abs(old[k]), 0.1)
        if abs(new[k] - old[k]) / scale >= min_rel:
            return True
    return False


# --------------------------------------------------------------------------- #
# Simulators for a single regime (continue from a given state)
# --------------------------------------------------------------------------- #
def _sim_ar(p: dict, n: int, state: tuple, rng) -> tuple[np.ndarray, tuple]:
    y1, y2 = state  # deviations from the mean, last two steps
    out = np.empty(n)
    for i in range(n):
        y = p["a1"] * y1 + p["a2"] * y2 + p["sigma"] * rng.standard_normal()
        out[i] = p["mu"] + y
        y1, y2 = y, y1
    return out, (y1, y2)


def _sim_osc(p: dict, n: int, state: tuple, rng, obs_noise=0.05, substeps=4):
    x, v = state
    dt = 1.0 / substeps
    out = np.empty(n)
    w, z, s = p["omega"], p["zeta"], p["sigma"]
    for i in range(n):
        for _ in range(substeps):  # Euler-Maruyama
            a = -2 * z * w * v - w ** 2 * x
            v = v + a * dt + s * np.sqrt(dt) * rng.standard_normal()
            x = x + v * dt
        out[i] = x + obs_noise * rng.standard_normal()
    return out, (x, v)


def _sample_dw_params(rng: np.random.Generator) -> dict:
    return {
        "alpha": rng.uniform(0.5, 2.0),   # well depth / separation
        "delta": rng.uniform(0.1, 0.5),   # damping
        "sigma": rng.uniform(0.25, 0.6),  # forcing noise (controls hopping rate)
    }


def _sim_double_well(p: dict, n: int, state: tuple, rng, obs_noise=0.05, substeps=10, dt_obs=0.5):
    """Stochastic Duffing / double-well: x'' = -delta x' + alpha x - x^3 + sigma dW.

    Nonlinear with a bimodal stationary distribution, so the predictive
    distribution near a barrier crossing is non-Gaussian - the setting where
    a flexible generative model should beat Gaussian/linear baselines.
    """
    x, v = state
    dt = dt_obs / substeps
    out = np.empty(n)
    a, d, s = p["alpha"], p["delta"], p["sigma"]
    for i in range(n):
        for _ in range(substeps):
            acc = -d * v + a * x - x ** 3
            v = v + acc * dt + s * np.sqrt(dt) * rng.standard_normal()
            x = x + v * dt
        out[i] = x + obs_noise * rng.standard_normal()
    return out, (x, v)


_FAMILIES = {
    "ar": (_sample_ar_params, _sim_ar, ("mu", "sigma", "a1"), (0.0, 0.0)),
    "oscillator": (_sample_osc_params, _sim_osc, ("omega",), (0.5, 0.0)),
    "double_well": (_sample_dw_params, _sim_double_well, ("alpha",), (1.0, 0.0)),
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def make_series(
    family: str,
    n_regimes: int,
    seg_len: tuple[int, int] = (150, 300),
    seed: int | None = None,
    min_rel_change: float = 0.4,
    burn_in: int = 100,
):
    """Simulate one series with ``n_regimes`` regimes.

    Returns ``(x, cps, params)`` where ``params`` is the list of regime
    parameter dicts (useful for interpretation plots).
    """
    if family not in _FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {list(_FAMILIES)}")
    sampler, sim, keys, state = _FAMILIES[family]
    rng = np.random.default_rng(seed)

    params, pieces, cps = [], [], []
    prev = None
    for k in range(n_regimes):
        p = sampler(rng)
        while not _distinct(p, prev, keys, min_rel_change):
            p = sampler(rng)
        n = int(rng.integers(seg_len[0], seg_len[1] + 1))
        if k == 0:  # discard burn-in so the first regime starts stationary
            _, state = sim(p, burn_in, state, rng)
        seg, state = sim(p, n, state, rng)
        if k > 0:
            cps.append(sum(len(s) for s in pieces))
        pieces.append(seg)
        params.append(p)
        prev = p
    return np.concatenate(pieces), np.asarray(cps, dtype=int), params


def make_dataset(family: str, n_series: int, n_regimes, seed: int = 0, **kw):
    """A list of ``(x, cps)`` pairs. ``n_regimes`` may be an int or (lo, hi)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_series):
        k = n_regimes if isinstance(n_regimes, int) else int(rng.integers(n_regimes[0], n_regimes[1] + 1))
        x, cps, _ = make_series(family, k, seed=int(rng.integers(2**31)), **kw)
        out.append((x, cps))
    return out


def windows(x: np.ndarray, context: int, horizon: int, stride: int = 1):
    """Slice a series into (context, future) pairs.

    Returns ``ctx`` (N, context), ``fut`` (N, horizon) and ``t`` (N,), where
    ``t`` is the index of the first future step, i.e. the time the window
    "asks" whether the next ``horizon`` points follow from the past.
    """
    T = len(x)
    ts = np.arange(context, T - horizon + 1, stride)
    idx_c = ts[:, None] + np.arange(-context, 0)[None, :]
    idx_f = ts[:, None] + np.arange(horizon)[None, :]
    return x[idx_c], x[idx_f], ts


def training_windows(dataset, context: int, horizon: int, stride: int = 2):
    """Windows that lie entirely inside one regime (no change point inside).

    The generative model is trained only on *stationary* behaviour, so a
    change point shows up as a future that is unlikely given its context.
    """
    C, F = [], []
    for x, cps in dataset:
        ctx, fut, ts = windows(x, context, horizon, stride)
        lo, hi = ts - context, ts + horizon  # window spans [lo, hi)
        ok = np.ones(len(ts), bool)
        for c in cps:
            ok &= ~((lo < c) & (c < hi))
        C.append(ctx[ok])
        F.append(fut[ok])
    return np.concatenate(C), np.concatenate(F)
