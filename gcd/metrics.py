"""Change-point detection metrics and probabilistic-forecast calibration."""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Change-point detection
# --------------------------------------------------------------------------- #
def match(pred: np.ndarray, true: np.ndarray, margin: int):
    """One-to-one greedy matching of predictions to true change points.

    Returns (tp, fp, fn, delays) where delays = pred - true for matched pairs.
    """
    pairs = sorted(
        ((abs(p - c), i, j) for i, p in enumerate(pred) for j, c in enumerate(true) if abs(p - c) <= margin)
    )
    used_p, used_t, delays = set(), set(), []
    for _, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        delays.append(int(pred[i] - true[j]))
    tp = len(used_p)
    return tp, len(pred) - tp, len(true) - tp, delays


def cp_scores(results: list[tuple[np.ndarray, np.ndarray]], margin: int = 20) -> dict:
    """Aggregate precision / recall / F1 / delay over many series.

    ``results`` is a list of ``(predicted_cps, true_cps)``.
    """
    TP = FP = FN = 0
    delays: list[int] = []
    for pred, true in results:
        tp, fp, fn, d = match(np.asarray(pred), np.asarray(true), margin)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        delays += d
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_abs_delay": float(np.mean(np.abs(delays))) if delays else None,
        "tp": TP,
        "fp": FP,
        "fn": FN,
    }


# --------------------------------------------------------------------------- #
# Calibration of predictive samples
# --------------------------------------------------------------------------- #
def interval_coverage(samples: np.ndarray, y: np.ndarray, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    """Empirical coverage of central prediction intervals.

    samples: (N, S, H) predictive samples; y: (N, H) observed futures.
    A calibrated model has coverage close to the nominal level.
    """
    out = {}
    for lv in levels:
        lo = np.quantile(samples, (1 - lv) / 2, axis=1)
        hi = np.quantile(samples, 1 - (1 - lv) / 2, axis=1)
        out[f"{lv:.2f}"] = float(((y >= lo) & (y <= hi)).mean())
    return out


def crps(samples: np.ndarray, y: np.ndarray) -> float:
    """Sample-based CRPS, averaged over windows and horizon steps (lower = better).

    CRPS = E|X - y| - 0.5 E|X - X'|, estimated with the sorted-sample identity.
    """
    S = samples.shape[1]
    term1 = np.abs(samples - y[:, None, :]).mean(1)
    xs = np.sort(samples, axis=1)
    w = (2 * np.arange(1, S + 1) - S - 1)[None, :, None]
    term2 = (w * xs).sum(1) / (S * S)  # = 0.5 * E|X - X'|
    return float((term1 - term2).mean())


def pit(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability integral transform values; uniform if calibrated."""
    return (samples <= y[:, None, :]).mean(1).ravel()


def energy_score(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multivariate energy score per window (a proper scoring rule).

    Used as a *likelihood-free* surprise score for models without an exact
    density (e.g. flow matching). Returns shape (N,).
    """
    t1 = np.linalg.norm(samples - y[:, None, :], axis=2).mean(1)
    d = samples[:, :, None, :] - samples[:, None, :, :]
    t2 = np.linalg.norm(d, axis=3).mean((1, 2))
    return t1 - 0.5 * t2
