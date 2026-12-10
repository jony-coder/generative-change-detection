"""Fast tests for the numpy parts (no PyTorch needed)."""
import numpy as np

from gcd.baselines import LinearGaussianModel, local_ar_nll
from gcd.data import make_series, training_windows, windows, make_dataset
from gcd.detect import calibrate_threshold, pick_peaks
from gcd.metrics import cp_scores, crps, interval_coverage, match
from gcd.normalize import denormalize, normalize


def test_series_and_windows():
    for fam in ["ar", "oscillator", "double_well"]:
        x, cps, params = make_series(fam, 4, seed=0)
        assert len(cps) == 3 and len(params) == 4 and np.all(np.diff(cps) > 0)
        c, f, t = windows(x, 48, 16)
        assert c.shape[1] == 48 and f.shape[1] == 16 and np.allclose(f[:, 0], x[t])


def test_training_windows_exclude_change_points():
    ds = make_dataset("ar", 3, 3, seed=1)
    ctx, fut = training_windows(ds, 20, 5, stride=1)
    total = sum(len(windows(x, 20, 5)[2]) for x, _ in ds)
    assert 0 < len(ctx) < total


def test_matching():
    tp, fp, fn, d = match(np.array([98, 300, 500]), np.array([100, 310, 700]), margin=20)
    assert (tp, fp, fn) == (2, 1, 1) and sorted(d) == [-10, -2]
    assert cp_scores([(np.array([100]), np.array([100]))])["f1"] == 1.0


def test_peaks_respect_min_dist():
    t = np.arange(100)
    s = np.zeros(100); s[[10, 12, 60]] = [5, 4, 3]
    assert list(pick_peaks(t, s, 1.0, min_dist=20)) == [10, 60]
    assert calibrate_threshold([np.arange(101.0)], 0.5) == 50.0


def test_calibration_metrics_on_perfect_model():
    rng = np.random.default_rng(0)
    samp, y = rng.standard_normal((4000, 400, 2)), rng.standard_normal((4000, 2))
    cov = interval_coverage(samp, y)
    assert all(abs(cov[k] - float(k)) < 0.02 for k in cov)
    # CRPS of N(0,1) forecast for N(0,1) outcome = 1/sqrt(pi)
    assert abs(crps(samp, y) - 1 / np.sqrt(np.pi)) < 0.02


def test_normalize_roundtrip_and_linear_gaussian():
    rng = np.random.default_rng(0)
    ctx, fut = rng.standard_normal((50, 10)) * 3 + 2, rng.standard_normal((50, 4))
    zc, zf, m, s = normalize(ctx, fut)
    assert np.allclose(denormalize(zf, m, s), fut)
    lg = LinearGaussianModel().fit(zc, zf)
    assert lg.sample(zc, 7).shape == (50, 7, 4) and np.isfinite(lg.nll(zc, zf)).all()


def test_local_ar_detects_obvious_jump():
    x = np.r_[np.zeros(100), 5 * np.ones(100)] + 0.1 * np.random.default_rng(0).standard_normal(200)
    c, f, t = windows(x, 40, 8)
    s = local_ar_nll(c, f)
    assert abs(t[np.argmax(s)] - 100) <= 8
