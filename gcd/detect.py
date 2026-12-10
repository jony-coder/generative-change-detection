"""Turn a per-time surprise score into change-point detections.

The threshold is *calibrated*: it is the q-quantile of the scores the same
model produces on held-out series that contain no change points. So q=0.995
means "accept about 0.5% of stationary time steps as false-alarm candidates",
instead of a hand-tuned magic number.
"""
from __future__ import annotations

import numpy as np


def smooth(s: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 1:
        return s
    kernel = np.ones(k) / k
    return np.convolve(s, kernel, mode="same")


def calibrate_threshold(null_scores: list[np.ndarray], q: float = 0.995) -> float:
    return float(np.quantile(np.concatenate(null_scores), q))


def pick_peaks(t: np.ndarray, s: np.ndarray, thr: float, min_dist: int = 50) -> np.ndarray:
    """Greedy non-maximum suppression of supra-threshold points."""
    order = np.argsort(-s)
    chosen: list[int] = []
    for i in order:
        if s[i] < thr:
            break
        if all(abs(t[i] - t[j]) >= min_dist for j in chosen):
            chosen.append(i)
    return np.sort(t[chosen]).astype(int)
