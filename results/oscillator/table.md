**oscillator**

| Model | Precision | Recall | F1 | Mean abs. delay | 90% PI coverage | CRPS |
|---|---|---|---|---|---|---|
| GLR (two-window Gaussian) | 0.55 | 0.39 | 0.45 | 8.4 | – | – |
| Local AR(4) (refit per window) | 0.56 | 0.47 | 0.51 | 5.7 | – | – |
| Linear-Gaussian (learned) | 0.41 | 0.12 | 0.18 | 8.6 | 0.90 | 0.376 |
| Normalizing flow (RealNVP) | 0.64 | 0.41 | 0.50 | 7.1 | 0.87 | 0.314 |
| Flow matching (energy score) | 0.38 | 0.28 | 0.32 | 8.6 | 0.83 | 0.326 |
