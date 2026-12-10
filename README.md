# Generative Change Detection

**Detecting regime changes in physical time series with conditional deep generative models, and checking whether their uncertainty can be trusted.**

A change point is a moment where a system's dynamics change. This project treats change detection as a *probabilistic forecasting* problem: train a generative model of

$$p_\theta(\,x_{t:t+H}\;\mid\;x_{t-C:t}\,)$$

on stationary behaviour only, then flag times where what actually happened was **surprising under the model**. The question is when a flexible generative model (a normalizing flow, or flow matching) does better than Gaussian/linear surprise, and whether its predictive uncertainty is **calibrated**.

It builds on my Master's thesis work on explainable change detection ([xcd](https://github.com/jony-coder/explainable-change-detection)) and on change points as interventions ([causal-change-points](https://github.com/jony-coder/causal-change-points)).

---

## Why a generative model?

Classical detectors (GLR, CUSUM, AR-residual tests) assume Gaussian, roughly linear dynamics. Many physical systems break that assumption. In a **stochastic double-well (Duffing) oscillator**, the particle sometimes hops across the barrier. That is ordinary behaviour, but a Gaussian model reads it as a huge surprise. The result is that either false alarms swamp the detector, or the calibrated threshold sits so high that real changes are missed. A model of the *full* conditional distribution (bimodal near the barrier) should be able to tell "rare but normal" apart from "the physics changed".

*See the detection figure under Results: classical scores spike at ordinary barrier hops, not at the true changes.*

## Method

| Component | What it does |
|---|---|
| **Context normalisation** | Each (context, future) pair is standardised by the context's mean/std; the Jacobian is added back to the likelihood. Models learn dynamics *shape*, and level/scale changes stay visible. |
| **Conditional RealNVP** (`gcd/models.py`) | 8 affine coupling layers + context-conditioned Gaussian base, context encoded by a 1-D CNN. **Exact log-likelihood**, so score = NLL per step. |
| **Conditional flow matching** | Rectified-flow velocity field $v_\theta(x,t,h)$, sampled with an ODE solver. No cheap exact likelihood, so score = **energy score** of the observation against samples (a proper scoring rule). |
| **Calibrated threshold** (`gcd/detect.py`) | The threshold is the 99.5% quantile of the model's own scores on held-out *change-free* series, a controlled false-alarm rate rather than a hand-tuned number. |
| **Uncertainty evaluation** (`gcd/metrics.py`) | Empirical coverage of 50/80/90/95% prediction intervals, CRPS and PIT on stationary data. |

**Baselines** (same pipeline): two-window Gaussian GLR · AR(4) refit on every context window · learned linear-Gaussian conditional model.

## Simulated systems (`gcd/data.py`)

| System | Dynamics | What changes |
|---|---|---|
| `ar` | AR(2) | mean / noise / coefficients (sanity check: linear models are well specified) |
| `oscillator` | stochastically forced damped harmonic oscillator (Euler–Maruyama) | natural frequency ω (≥40%) |
| `double_well` | stochastic Duffing: ẍ = −δẋ + αx − x³ + σξ | well depth α (≥40%) |

Training uses only windows inside a single regime. Test series contain 2–4 change points each. A detection counts if it is within ±25 steps of a true change (one-to-one matching).

## Results

*Config: context 48, horizon 16, threshold = 99.5% null quantile, margin ±25, seed 0; 200 train / 30 null / 40 test series per system (127 change points). Reproduce with `python experiments/run.py --family all`.*

<!-- RESULTS:START -->
| System | Model | Precision | Recall | F1 | Mean abs. delay | 90% PI coverage | CRPS |
|---|---|---|---|---|---|---|---|
| ar | GLR | 0.89 | 0.72 | **0.80** | 2.9 | – | – |
| ar | Local AR(4) | 0.74 | 0.83 | 0.78 | 2.2 | – | – |
| ar | Linear-Gaussian | 0.55 | 0.46 | 0.50 | 3.4 | 0.90 | 0.376 |
| ar | **Normalizing flow** | 0.65 | 0.83 | 0.73 | 3.0 | 0.89 | 0.369 |
| ar | Flow matching | 0.64 | 0.50 | 0.56 | 2.2 | 0.86 | 0.372 |
| oscillator | GLR | 0.55 | 0.39 | 0.45 | 8.4 | – | – |
| oscillator | Local AR(4) | 0.56 | 0.47 | **0.51** | 5.7 | – | – |
| oscillator | Linear-Gaussian | 0.41 | 0.12 | 0.18 | 8.6 | 0.90 | 0.376 |
| oscillator | **Normalizing flow** | 0.64 | 0.41 | 0.50 | 7.1 | 0.87 | 0.314 |
| oscillator | Flow matching | 0.38 | 0.28 | 0.32 | 8.6 | 0.83 | 0.326 |
| double_well | GLR | 0.00 | 0.00 | 0.00 | – | – | – |
| double_well | Local AR(4) | 0.23 | 0.06 | 0.09 | 2.9 | – | – |
| double_well | Linear-Gaussian | 0.23 | 0.04 | 0.07 | 7.2 | 0.92 | 0.432 |
| double_well | **Normalizing flow** | 0.36 | 0.21 | **0.27** | 7.3 | 0.87 | 0.373 |
| double_well | Flow matching | 0.28 | 0.08 | 0.12 | 2.7 | 0.84 | 0.378 |

Best F1 per system in bold. Measured on a MacBook Air CPU; the deep models train in about 1 minute each.

**Takeaways**

- **Double-well (nonlinear, bimodal): the flow detects about 3× better than every classical detector** (F1 0.27 vs. at most 0.09). Classical scores spike at ordinary barrier hops, which forces a high calibrated threshold, so real changes get missed. The flow has learned that hops happen.
- **Oscillator:** the flow matches the best classical detector (F1 0.50 vs. 0.51) and gives the most accurate probabilistic forecasts (lowest CRPS, 0.314).
- **AR (linear, Gaussian):** classical GLR wins (0.80), as expected when its assumptions are exactly true. The flow is competitive (0.73) and has the best CRPS.
- **Flow matching** scored with a sample-based energy score is consistently weaker than the exact-likelihood flow. That is evidence that, for detection, an exact likelihood matters more than sample quality.

![Detections on the double-well](docs/double_well_detections.png)
*Double-well test series. The flow (row 5) is the only detector whose score crosses its calibrated threshold (dashed) at real changes (red).*

![Flow forecasts](docs/double_well_forecast_fan.png)
*Flow predictive distributions: some imagined futures hop to the other well, so a hop is not a surprise.*

**Calibration (double-well, stationary data).** Nominal 50% intervals cover 63% of outcomes for the linear-Gaussian model (too wide in the centre), 46% for the flow and 43% for flow matching. Nominal 90% intervals cover 92%, 87% and 84%. The deep models fit better overall (lower CRPS) but are **slightly over-confident**.

![Calibration](docs/double_well_calibration.png)
<!-- RESULTS:END -->


## Limitations (honest notes)

- **Recall on the double-well is still modest (21%).** The flow is clearly better than the baselines, but most changes are still missed at a 0.5% false-alarm budget. Longer horizons and stale-vs-fresh context likelihood ratios are the next things to try.
- **Over-confidence.** The deep models' 90% intervals cover 84–87%. Post-hoc recalibration (e.g. conformal prediction) is a natural fix.
- **Single seed.** Training is not bit-for-bit deterministic: two runs gave double-well flow F1 0.28 and 0.27. Multi-seed confidence intervals are future work.
- **Slow-onset changes.** In the oscillator, a frequency change shows up gradually as the amplitude re-equilibrates over many periods. Short-horizon predictive surprise is a weak signal for this, for *every* model here. Longer horizons, or scoring stale-context against fresh-context likelihoods, are natural next steps.
- **Well-specified linear data.** On the AR system, classical detectors match the true model class. A deep generative model is not expected to win there; this is a sanity check.
- **Flow matching scores** use a sample-based energy score (no exact likelihood). Exact likelihoods via the ODE trace are possible but much slower.
- Synthetic data only. Real-data evaluation (e.g. sensor / remote-sensing series from my thesis) is future work.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                          # numpy + PyTorch tests
python experiments/run.py --family double_well     # one system (~minutes on a laptop CPU)
python experiments/run.py --family all             # everything
python experiments/run.py --family oscillator --models localar flow --horizon 32
```

Each run writes `results/<system>/{results.json, table.md, detections.png, calibration.png, forecast_fan.png}`.

## Interactive demo (Streamlit)

```bash
streamlit run app.py
```

- **▶ Live stream:** data arrives one step at a time, like a sensor feed. At every step the model forecasts the next 16 steps (a fan of possible futures); 16 steps later, that forecast is checked against what actually happened. When reality keeps landing outside the expected range, the surprise crosses the calibrated threshold and an alarm fires. It is strictly causal: the model never sees data that has not arrived yet.
- **Whole-series view:** compare every detector's surprise score, threshold and detections on a full simulated series.
- **Forecast explorer:** move through time and watch the model's imagined futures (50% and 90% intervals) against what actually happened, including at a change point.
- **Benchmark results:** the saved tables and figures from `experiments/run.py`.

![Live stream in the app](docs/app_live_stream.png)
*Live stream on the double-well with the normalizing flow. Data arrives one step at a time. The blue fan is the forecast for the next 16 steps; the purple fan is the forecast made 16 steps ago, now checked against what actually happened (dots). The table at the end shows which true changes were caught: here the change at t=459 was detected 13 steps later, and two subtler changes were missed, consistent with the modest recall reported above.*

![Forecast explorer in the app](docs/app_forecast_explorer.png)
*Forecast explorer: pick any time and model, and compare its imagined futures (thin lines) and 50%/90% intervals with what actually happened.*

Deep models train on first use and are cached in `checkpoints/` (about 1 minute per model on a laptop CPU).

## Repository layout

```
gcd/
  data.py        simulators (AR, harmonic oscillator, double-well) + windowing
  normalize.py   context normalisation with likelihood Jacobian
  models.py      conditional RealNVP, conditional flow matching, training loop
  scorers.py     common interface for all detectors
  baselines.py   GLR, local AR, linear-Gaussian
  detect.py      calibrated thresholds, peak picking
  metrics.py     F1/delay with tolerance, coverage, CRPS, PIT, energy score
experiments/run.py
app.py           Streamlit demo
tests/
```

## License

MIT
