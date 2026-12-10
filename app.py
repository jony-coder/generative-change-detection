"""Streamlit demo: generative change detection on simulated physical systems.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gcd.data import make_dataset, make_series, windows  # noqa: E402
from gcd.detect import calibrate_threshold, pick_peaks, smooth  # noqa: E402
from gcd.metrics import cp_scores  # noqa: E402
from gcd.scorers import REGISTRY  # noqa: E402

C, H = 48, 16
CKPT_DIR = ROOT / "checkpoints"
FAMILIES = {
    "double_well": "Double-well (Duffing) oscillator — nonlinear, bimodal",
    "oscillator": "Damped harmonic oscillator — frequency changes",
    "ar": "AR(2) process — linear sanity check",
}
MODEL_LABELS = {
    "glr": "GLR (classical)",
    "localar": "Local AR (classical)",
    "lingauss": "Linear-Gaussian (learned)",
    "flow": "Normalizing flow (deep generative)",
    "fm": "Flow matching (deep generative, slower)",
}
DEEP = ("flow", "fm")
COLORS = {"glr": "#8c8c8c", "localar": "#b07aa1", "lingauss": "#f28e2b", "flow": "#4e79a7", "fm": "#59a14f"}

st.set_page_config(page_title="Generative Change Detection", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Cached model building
# --------------------------------------------------------------------------- #
def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


@st.cache_resource(show_spinner=False)
def get_scorer(key: str, family: str, epochs: int, n_train: int):
    """Fit (or load from checkpoints/) one detector for one system."""
    kw = {"epochs": epochs, "seed": 0, "verbose": False, "device": "cpu"} if key in DEEP else {}
    sc = REGISTRY[key](C, H, **kw)
    if key in DEEP:
        import torch

        ckpt = CKPT_DIR / f"{family}_{key}_C{C}_H{H}_e{epochs}_n{n_train}.pt"
        if ckpt.exists():
            sc.model = sc._build()
            sc.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            sc.model.eval()
            return sc
        sc.fit(make_dataset(family, n_train, 1, seed=0))
        CKPT_DIR.mkdir(exist_ok=True)
        torch.save(sc.model.state_dict(), ckpt)
        return sc
    return sc.fit(make_dataset(family, n_train, 1, seed=0))


def smoothed_score(sc, x, k):
    t, s = sc.score(x)
    return t, smooth(s, k)


def causal_smooth(s: np.ndarray, k: int) -> np.ndarray:
    """Trailing moving average: uses only the current and past scores (no peeking)."""
    if k <= 1:
        return s
    c = np.cumsum(np.r_[0.0, s])
    i = np.arange(len(s))
    lo = np.maximum(0, i - k + 1)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


@st.cache_data(show_spinner=False)
def get_threshold_causal(key, family, epochs, n_train, q, k, n_null=30) -> float:
    sc = get_scorer(key, family, epochs, n_train)
    null = make_dataset(family, n_null, 1, seed=1)
    return calibrate_threshold([causal_smooth(sc.score(x_)[1], k) for x_, _ in null], q)


@st.cache_data(show_spinner=False)
def stream_scores(key, family, epochs, n_train, seed, n_regimes, k):
    """Surprise for every forecast window of the series. During streaming, the
    score of the window starting at t is only revealed once t + H steps exist."""
    sc = get_scorer(key, family, epochs, n_train)
    x_, _, _ = make_series(family, n_regimes, seed=seed)
    t, s = sc.score(x_)
    return t, causal_smooth(s, k)


@st.cache_data(show_spinner=False)
def get_threshold(key: str, family: str, epochs: int, n_train: int, q: float, k: int, n_null: int = 30) -> float:
    """Threshold = q-quantile of this model's scores on change-free series."""
    sc = get_scorer(key, family, epochs, n_train)
    null = make_dataset(family, n_null, 1, seed=1)
    return calibrate_threshold([smoothed_score(sc, x, k)[1] for x, _ in null], q)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.header("Settings")
family = st.sidebar.selectbox("Physical system", list(FAMILIES), format_func=lambda f: FAMILIES[f])
has_torch = _torch_available()
available = [m for m in MODEL_LABELS if has_torch or m not in DEEP]
models = st.sidebar.multiselect(
    "Detectors", available, default=[m for m in ("localar", "lingauss", "flow") if m in available],
    format_func=lambda m: MODEL_LABELS[m],
)
if not has_torch:
    st.sidebar.warning("PyTorch not installed — deep models hidden.")

st.sidebar.subheader("Test series")
n_regimes = st.sidebar.slider("Number of regimes", 2, 6, 4)
seed = st.sidebar.number_input("Random seed", 0, 10_000, 7, step=1)

st.sidebar.subheader("Detection")
q = st.sidebar.select_slider("False-alarm quantile q", [0.98, 0.99, 0.995, 0.999], value=0.995,
                             help="Threshold = q-quantile of scores on change-free data.")
margin = st.sidebar.slider("Tolerance (± steps)", 5, 50, 25)
k_smooth = st.sidebar.slider("Score smoothing", 1, 15, 5)

with st.sidebar.expander("Training (deep models)"):
    epochs = st.slider("Max epochs", 10, 80, 60, 10)
    n_train = st.slider("Training series", 50, 300, 200, 50)
    st.caption("First run trains and caches to `checkpoints/` (~1 min per model on a laptop CPU).")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Generative Change Detection")
st.markdown(
    "A model learns **how a physical system normally behaves** and imagines many possible futures. "
    "When what actually happens is **surprising under the model**, we flag a **change point**. "
    "The question: does a deep generative model (normalizing flow) separate *rare-but-normal* "
    "events from *real changes in the physics* better than classical detectors?"
)

tab_live, tab_demo, tab_fan, tab_bench, tab_how = st.tabs(
    ["▶ Live stream", "Whole-series view", "Forecast explorer", "Benchmark results", "How it works"])

x, cps, params = make_series(family, n_regimes, seed=int(seed))

# Fit / load models once, with progress
scorers, thresholds = {}, {}
if models:
    prog = st.progress(0.0, text="Preparing detectors ...")
    for i, m in enumerate(models):
        prog.progress(i / len(models), text=f"Preparing {MODEL_LABELS[m]} (cached after the first run) ...")
        scorers[m] = get_scorer(m, family, epochs, n_train)
        thresholds[m] = get_threshold(m, family, epochs, n_train, q, k_smooth)
    prog.empty()

# --------------------------------------------------------------------------- #
# Tab 0: live stream
# --------------------------------------------------------------------------- #
def draw_stream_frame(now, lm, thr, ts, ss, alarms, win, n_samp=150):
    """One frame: data seen so far, a forecast checked against reality, and a new forecast."""
    lo = max(0, now - win)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax.plot(np.arange(lo, now), x[lo:now], color="0.15", lw=0.9, label="data received so far")

    p = now - H  # forecast made H steps ago -> now fully checkable
    if p - C >= 0:
        samp = scorers[lm].sample(x[p - C:p][None, :], n_samp)[0]
        tt = np.arange(p, p + H)
        ax.fill_between(tt, np.quantile(samp, 0.05, 0), np.quantile(samp, 0.95, 0), color="#7b3294", alpha=0.18,
                        lw=0, label=f"forecast made at t={p} (90%)")
        ax.plot(tt, x[p:now], "o", color="#7b3294", ms=3, label="what actually happened")
    if now - C >= 0:
        samp = scorers[lm].sample(x[now - C:now][None, :], n_samp)[0]
        tt = np.arange(now, now + H)
        ax.fill_between(tt, np.quantile(samp, 0.05, 0), np.quantile(samp, 0.95, 0), color=COLORS[lm], alpha=0.2, lw=0,
                        label="forecast for the next 16 steps (90%)")
        ax.fill_between(tt, np.quantile(samp, 0.25, 0), np.quantile(samp, 0.75, 0), color=COLORS[lm], alpha=0.35, lw=0)
        for j in range(4):
            ax.plot(tt, samp[j], color=COLORS[lm], lw=0.6, alpha=0.8)

    for a in (ax, ax2):
        a.axvline(now, color="k", lw=1.2)
        for c in cps:
            if lo <= c <= now:
                a.axvline(c, color="tab:red", lw=1, alpha=0.6)
        for al in alarms:
            if al["t"] >= lo:
                a.axvline(al["t"], color="k", ls=":", lw=1)
    ax.text(now, ax.get_ylim()[1], " now", va="top", fontsize=9)
    for al in alarms:
        if al["t"] >= lo:
            ax.plot(al["t"], ax.get_ylim()[1], "v", color="k", ms=9, clip_on=False)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax.set_ylabel("signal")

    known = ts + H <= now
    ax2.plot(ts[known], ss[known], color=COLORS[lm], lw=1)
    ax2.axhline(thr, ls="--", color="0.4", lw=0.8)
    ax2.set_ylabel("surprise")
    ax2.set_xlim(lo, max(now + H + 5, lo + win))
    ax2.set_xlabel("time step   (red = true change, revealed once it has happened; ▼ = alarm)")
    fig.tight_layout()
    return fig


with tab_live:
    live_models = [m for m in models if getattr(scorers.get(m), "can_sample", False)]
    if not live_models:
        st.info("Select a generative detector (Linear-Gaussian or normalizing flow) in the sidebar.")
    else:
        c1, c2, c3, c4 = st.columns([2, 1.3, 1.3, 1])
        lm = c1.selectbox("Model", live_models, index=live_models.index("flow") if "flow" in live_models else 0,
                          format_func=lambda m: MODEL_LABELS[m])
        speed = c2.select_slider("Speed", ["slow", "normal", "fast"], value="normal")
        win = c3.select_slider("Visible window", [150, 250, 400], value=250)
        c4.write("")
        start = c4.button("▶ Start", type="primary", use_container_width=True)
        st.caption(
            "Data arrives one step at a time. **Blue fan**: what the model expects in the next 16 steps. "
            "**Purple**: the forecast it made 16 steps ago, now checked against reality. If reality falls far "
            "outside the expected range, **surprise** rises; crossing the dashed threshold raises an **alarm**. "
            "Change any control to stop."
        )
        thr = get_threshold_causal(lm, family, epochs, n_train, q, k_smooth)
        ts, ss = stream_scores(lm, family, epochs, n_train, int(seed), n_regimes, k_smooth)
        status, plot_slot, table_slot = st.empty(), st.empty(), st.empty()

        if not start:
            now0 = min(C + H + 60, len(x))
            fig = draw_stream_frame(now0, lm, thr, ts, ss, [], win)
            plot_slot.pyplot(fig)
            plt.close(fig)
            status.info("Press **▶ Start** to stream this series through the model.")
        else:
            import time

            step, delay = {"slow": (1, 0.12), "normal": (2, 0.03), "fast": (5, 0.0)}[speed]
            alarms, last_t, j = [], -(10 ** 9), 0
            for now in range(C + H, len(x) + 1, step):
                new_alarm = None
                while j < len(ts) and ts[j] + H <= now:  # windows that just became checkable
                    if ss[j] >= thr and ts[j] - last_t >= 50:
                        new_alarm = {"t": int(ts[j]), "raised_at": now}
                        alarms.append(new_alarm)
                        last_t = ts[j]
                    j += 1
                fig = draw_stream_frame(now, lm, thr, ts, ss, alarms, win)
                plot_slot.pyplot(fig)
                plt.close(fig)
                if new_alarm:
                    status.error(f"🚨 t = {now}: change detected (starting around t = {new_alarm['t']})")
                elif not alarms or now - alarms[-1]["raised_at"] > 30:
                    status.info(f"t = {now} / {len(x)} · alarms so far: {len(alarms)}")
                if delay:
                    time.sleep(delay)

            rows = []
            used = set()
            for c in cps:
                hit = next((a for a in alarms if abs(a["t"] - c) <= margin and a["t"] not in used), None)
                if hit:
                    used.add(hit["t"])
                rows.append({"True change at": int(c), "Detected?": "✅" if hit else "❌ missed",
                             "Alarm raised at time": hit["raised_at"] if hit else None,
                             "Steps after the change": hit["raised_at"] - int(c) if hit else None})
            fa = [a for a in alarms if a["t"] not in used]
            status.success(f"Stream finished: {len(used)}/{len(cps)} changes caught, {len(fa)} false alarm(s).")
            table_slot.dataframe(rows, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 1: whole-series view
# --------------------------------------------------------------------------- #
with tab_demo:
    if not models:
        st.info("Pick at least one detector in the sidebar.")
    else:
        rows, results = [], {}
        for m in models:
            t, s = smoothed_score(scorers[m], x, k_smooth)
            pred = pick_peaks(t, s, thresholds[m], min_dist=50)
            r = cp_scores([(pred, cps)], margin)
            results[m] = (t, s, pred)
            rows.append({"Detector": MODEL_LABELS[m], "Detections": len(pred), "Correct": r["tp"],
                         "False alarms": r["fp"], "Missed": r["fn"], "F1": round(r["f1"], 2)})

        fig, axes = plt.subplots(1 + len(models), 1, figsize=(12, 1.9 * (1 + len(models))), sharex=True)
        axes = np.atleast_1d(axes)
        axes[0].plot(x, lw=0.7, color="0.15")
        axes[0].set_ylabel("signal")
        axes[0].set_title("Simulated series — red lines are the true change points", fontsize=10)
        for i, m in enumerate(models):
            t, s, pred = results[m]
            a = axes[i + 1]
            a.plot(t, s, lw=0.9, color=COLORS[m])
            a.axhline(thresholds[m], ls="--", color="0.4", lw=0.8)
            if len(pred):
                a.plot(pred, np.interp(pred, t, s), "v", color="k", ms=7)
            a.set_ylabel(m, fontsize=9)
        for a in axes:
            for c in cps:
                a.axvline(c, color="tab:red", lw=1, alpha=0.6)
        axes[-1].set_xlabel("time step")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Dashed line = calibrated threshold, ▼ = detected change.")

        st.subheader("On this series")
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("One series is a noisy test — see *Benchmark results* for averages over 40 series.")

        with st.expander("True regime parameters"):
            starts = [0, *cps.tolist()]
            st.dataframe([{"Regime starts at": s0, **{k: round(v, 3) for k, v in p.items()}}
                          for s0, p in zip(starts, params)], hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 2: forecast explorer
# --------------------------------------------------------------------------- #
with tab_fan:
    samplers = [m for m in models if getattr(scorers.get(m), "can_sample", False)]
    if not samplers:
        st.info("Select a generative detector (Linear-Gaussian, flow or flow matching) to explore forecasts.")
    else:
        c1, c2 = st.columns([1, 3])
        with c1:
            fm_ = st.radio("Model", samplers, format_func=lambda m: MODEL_LABELS[m])
            near = st.selectbox("Jump to", ["(free)"] + [f"change at t={c}" for c in cps])
            default_t = int(near.split("=")[1]) if near != "(free)" else len(x) // 2
            t0 = st.slider("Forecast start t", C, len(x) - H, min(max(default_t, C), len(x) - H))
            n_s = st.slider("Samples", 50, 500, 200, 50)
        ctx = x[t0 - C:t0][None, :]
        samp = scorers[fm_].sample(ctx, n_s)[0]
        tt = np.arange(t0, t0 + H)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(np.arange(t0 - C, t0), ctx[0], color="0.15", lw=1.2, label="context (what the model sees)")
        for lv, a in ((0.9, 0.18), (0.5, 0.35)):
            lo, hi = np.quantile(samp, (1 - lv) / 2, 0), np.quantile(samp, 1 - (1 - lv) / 2, 0)
            ax.fill_between(tt, lo, hi, alpha=a, color=COLORS[fm_], lw=0, label=f"{int(lv * 100)}% interval")
        for j in range(min(6, n_s)):
            ax.plot(tt, samp[j], color=COLORS[fm_], lw=0.6, alpha=0.7)
        ax.plot(tt, x[t0:t0 + H], "ko", ms=3.5, label="what actually happened")
        for c in cps:
            if t0 - C <= c <= t0 + H:
                ax.axvline(c, color="tab:red", lw=1.2, label="true change")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_xlabel("time step")
        fig.tight_layout()
        with c2:
            st.pyplot(fig)
        plt.close(fig)
        inside = ((x[t0:t0 + H] >= np.quantile(samp, 0.05, 0)) & (x[t0:t0 + H] <= np.quantile(samp, 0.95, 0))).mean()
        st.markdown(f"**{inside:.0%}** of the observed points fall inside the model's 90% interval "
                    "(≈90% expected when nothing changed). Thin lines are individual imagined futures.")

# --------------------------------------------------------------------------- #
# Tab 3: benchmark
# --------------------------------------------------------------------------- #
with tab_bench:
    res_file = ROOT / "results" / family / "results.json"
    if not res_file.exists():
        st.info(f"No saved benchmark for this system yet. Run `python experiments/run.py --family {family}`.")
    else:
        data = json.loads(res_file.read_text())
        st.markdown(f"**{data['n_change_points']} change points** across {data['config']['n_test']} test series "
                    f"(threshold q={data['config']['q']}, tolerance ±{data['config']['margin']}).")
        table = []
        for k_, r in data["results"].items():
            table.append({"Model": r["name"], "Precision": round(r["precision"], 2), "Recall": round(r["recall"], 2),
                          "F1": round(r["f1"], 2),
                          "90% interval coverage": round(r["coverage"]["0.90"], 2) if "coverage" in r else None,
                          "CRPS": round(r["crps"], 3) if "crps" in r else None})
        st.dataframe(table, hide_index=True, use_container_width=True)
        f1 = {r["name"]: r["f1"] for r in data["results"].values()}
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.barh(list(f1), list(f1.values()), color=[COLORS.get(k_, "0.5") for k_ in data["results"]])
        ax.set_xlabel("F1 (higher is better)")
        ax.invert_yaxis()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        for name, cap in [("calibration.png", "Calibration: closer to the diagonal = more trustworthy uncertainty"),
                          ("detections.png", "Example test series"),
                          ("forecast_fan.png", "Flow predictive distributions")]:
            p = ROOT / "results" / family / name
            if p.exists():
                st.image(str(p), caption=cap)

# --------------------------------------------------------------------------- #
# Tab 4: explanation
# --------------------------------------------------------------------------- #
with tab_how:
    st.markdown(
        r"""
**1. Learn normal behaviour.** Each model is trained only on stretches *without* changes to estimate
$p(\text{next }16\text{ steps} \mid \text{previous }48\text{ steps})$.

**2. Imagine futures.** A generative model can sample many plausible futures, giving honest uncertainty
instead of one guess.

**3. Measure surprise.** The change score is how unlikely the real future is under the model
(negative log-likelihood for the flow; an energy score for flow matching).

**4. Calibrated alarm.** The threshold is the q-quantile of the model's own scores on change-free data,
so q controls the false-alarm rate instead of a hand-picked number.

**Why it matters on the double-well:** the particle sometimes hops between the two wells. That is
normal, but Gaussian models treat each hop as a huge surprise. A normalizing flow can learn that hops
happen, so it can save its alarms for real changes in the physics.

**Honest limitations:** slow-onset changes (oscillator) are hard for every model; on linear AR data
classical detectors are already well specified; deep models here are slightly over-confident.
"""
    )
    st.markdown("Code: [github.com/jony-coder/generative-change-detection](https://github.com/jony-coder/generative-change-detection)")
