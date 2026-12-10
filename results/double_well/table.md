**double_well**

| Model | Precision | Recall | F1 | Mean abs. delay | 90% PI coverage | CRPS |
|---|---|---|---|---|---|---|
| GLR (two-window Gaussian) | 0.00 | 0.00 | 0.00 | – | – | – |
| Local AR(4) (refit per window) | 0.23 | 0.06 | 0.09 | 2.9 | – | – |
| Linear-Gaussian (learned) | 0.23 | 0.04 | 0.07 | 7.2 | 0.92 | 0.432 |
| Normalizing flow (RealNVP) | 0.36 | 0.21 | 0.27 | 7.3 | 0.87 | 0.373 |
| Flow matching (energy score) | 0.28 | 0.08 | 0.12 | 2.7 | 0.84 | 0.378 |
