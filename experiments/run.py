"""Benchmark change-point detectors on simulated systems.

Example
-------
    python experiments/run.py --family double_well
    python experiments/run.py --family all --models glr localar lingauss flow fm

Outputs (in results/<family>/):
    results.json         all numbers
    table.md             markdown table for the README
    detections.png       example test series with every model's score
    calibration.png      reliability diagram of predictive intervals
    forecast_fan.png     flow predictive samples on example windows
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcd.data import make_dataset, windows  # noqa: E402
from gcd.detect import calibrate_threshold, pick_peaks, smooth  # noqa: E402
from gcd.metrics import cp_scores, crps, interval_coverage  # noqa: E402
from gcd.scorers import REGISTRY  # noqa: E402

LEVELS = (0.5, 0.8, 0.9, 0.95)


def run_family(family: str, args) -> dict:
    out_dir = Path(args.out) / family
    out_dir.mkdir(parents=True, exist_ok=True)
    C, H = args.context, args.horizon

    train = make_dataset(family, args.n_train, 1, seed=args.seed)          # stationary only
    null = make_dataset(family, args.n_null, 1, seed=args.seed + 1)        # threshold calibration
    test = make_dataset(family, args.n_test, (3, 5), seed=args.seed + 2)   # with change points
    n_cps = sum(len(c) for _, c in test)
    print(f"\n=== {family}: {len(train)} train / {len(null)} null / {len(test)} test series, {n_cps} change points")

    results, scored = {}, {}
    for key in args.models:
        t0 = time.time()
        kw = {"epochs": args.epochs, "device": args.device, "seed": args.seed} if key in ("flow", "fm") else {}
        sc = REGISTRY[key](C, H, **kw)
        print(f"\n[{key}] {sc.name}: fitting ...")
        sc.fit(train)
        fit_s = time.time() - t0

        def scored_series(x):
            t, s = sc.score(x)
            return t, smooth(s, args.smooth)

        thr = calibrate_threshold([scored_series(x)[1] for x, _ in null], args.q)
        test_scores = [scored_series(x) for x, _ in test]
        preds = [pick_peaks(t, s, thr, args.min_dist) for t, s in test_scores]
        cp = cp_scores(list(zip(preds, [c for _, c in test])), args.margin)
        r = {"name": sc.name, "threshold": thr, "fit_seconds": round(fit_s, 1), **cp}

        if getattr(sc, "can_sample", False):  # calibration on stationary data
            ctx, fut = [], []
            for x, _ in null:
                c, f, _ = windows(x, C, H, stride=4)
                ctx.append(c)
                fut.append(f)
            ctx, fut = np.concatenate(ctx), np.concatenate(fut)
            samp = sc.sample(ctx, args.n_samples)
            r["coverage"] = interval_coverage(samp, fut, LEVELS)
            r["crps"] = crps(samp, fut)
        if hasattr(sc, "train_info"):
            r["best_val_loss"] = sc.train_info["best_val"]
            r["epochs_run"] = len(sc.train_info["history"])

        r["total_seconds"] = round(time.time() - t0, 1)
        results[key] = r
        scored[key] = (sc, thr, test_scores, preds)
        print(f"[{key}] P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f} "
              f"delay={r['mean_abs_delay']} ({r['total_seconds']}s)")

    meta = {k: getattr(args, k) for k in ("context", "horizon", "q", "margin", "min_dist", "smooth",
                                           "n_train", "n_null", "n_test", "seed", "epochs")}
    payload = {"family": family, "n_change_points": n_cps, "config": meta, "results": results}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "table.md").write_text(markdown_table(family, results))
    print("\n" + markdown_table(family, results))

    if not args.no_plots:
        plot_detections(out_dir / "detections.png", test, scored, family)
        plot_calibration(out_dir / "calibration.png", results, family)
        if "flow" in scored:
            plot_fan(out_dir / "forecast_fan.png", test, scored["flow"][0], C, H, family)
    return payload


def markdown_table(family, results) -> str:
    rows = [f"**{family}**\n",
            "| Model | Precision | Recall | F1 | Mean abs. delay | 90% PI coverage | CRPS |",
            "|---|---|---|---|---|---|---|"]
    for r in results.values():
        delay = f"{r['mean_abs_delay']:.1f}" if r["mean_abs_delay"] is not None else "–"
        cov = r.get("coverage", {}).get("0.90")
        cov_s = f"{cov:.2f}" if cov is not None else "–"
        crps_s = f"{r['crps']:.3f}" if "crps" in r else "–"
        rows.append(f"| {r['name']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | "
                    f"{delay} | {cov_s} | {crps_s} |")
    return "\n".join(rows) + "\n"


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_detections(path, test, scored, family, n_show=2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(scored)
    fig, axes = plt.subplots(1 + len(keys), n_show, figsize=(7 * n_show, 1.6 * (1 + len(keys))), sharex="col",
                             squeeze=False)
    for j in range(n_show):
        x, cps = test[j]
        ax = axes[0, j]
        ax.plot(x, lw=0.7, color="0.2")
        ax.set_title(f"{family} - test series {j}  (red = true change, triangles = detections)", fontsize=9)
        for c in cps:
            for a in axes[:, j]:
                a.axvline(c, color="tab:red", lw=1, alpha=0.6)
        for i, k in enumerate(keys):
            sc, thr, ts, preds = scored[k]
            t, s = ts[j]
            a = axes[i + 1, j]
            a.plot(t, s, lw=0.9)
            a.axhline(thr, ls="--", color="0.5", lw=0.8)
            p = preds[j]
            if len(p):
                a.plot(p, np.interp(p, t, s), "v", color="k", ms=5)
            a.set_ylabel(k, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_calibration(path, results, family):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0.4, 1], [0.4, 1], "k--", lw=0.8, label="perfect")
    for k, r in results.items():
        if "coverage" in r:
            lv = [float(v) for v in r["coverage"]]
            ax.plot(lv, list(r["coverage"].values()), "o-", label=k)
    ax.set_xlabel("nominal interval level")
    ax.set_ylabel("empirical coverage")
    ax.set_title(f"Calibration on stationary data ({family})", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fan(path, test, flow, C, H, family, n_windows=3, n_samples=300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, cps = test[0]
    # one window just before a change, one straddling it, one well inside a regime
    c0 = int(cps[0])
    starts = [max(C, c0 - H - 30), c0, max(C, c0 + 80)]
    fig, axes = plt.subplots(1, n_windows, figsize=(4.5 * n_windows, 3), squeeze=False)
    for ax, t0 in zip(axes[0], starts[:n_windows]):
        ctx = x[t0 - C:t0][None, :]
        samp = flow.sample(ctx, n_samples)[0]
        tt = np.arange(t0, t0 + H)
        ax.plot(np.arange(t0 - C, t0), ctx[0], color="0.2", lw=1)
        for lv, a in ((0.9, 0.2), (0.5, 0.35)):
            lo, hi = np.quantile(samp, (1 - lv) / 2, 0), np.quantile(samp, 1 - (1 - lv) / 2, 0)
            ax.fill_between(tt, lo, hi, alpha=a, color="tab:blue", lw=0, label=f"{int(lv * 100)}% PI")
        for k in range(5):
            ax.plot(tt, samp[k], color="tab:blue", lw=0.5, alpha=0.6)
        ax.plot(tt, x[t0:t0 + H], "k.", ms=3, label="observed")
        for c in cps:
            if t0 - C <= c <= t0 + H:
                ax.axvline(c, color="tab:red", lw=1)
        ax.set_title(f"t = {t0}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Flow predictive distribution ({family})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="double_well", choices=["ar", "oscillator", "double_well", "all"])
    p.add_argument("--models", nargs="+", default=["glr", "localar", "lingauss", "flow", "fm"], choices=list(REGISTRY))
    p.add_argument("--context", type=int, default=48)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--q", type=float, default=0.995, help="null quantile used as detection threshold")
    p.add_argument("--margin", type=int, default=25, help="tolerance (steps) for a correct detection")
    p.add_argument("--min-dist", type=int, default=50)
    p.add_argument("--smooth", type=int, default=5)
    p.add_argument("--n-train", type=int, default=200)
    p.add_argument("--n-null", type=int, default=30)
    p.add_argument("--n-test", type=int, default=40)
    p.add_argument("--n-samples", type=int, default=200, help="samples for calibration metrics")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    fams = ["ar", "oscillator", "double_well"] if args.family == "all" else [args.family]
    for f in fams:
        run_family(f, args)


if __name__ == "__main__":
    main()
