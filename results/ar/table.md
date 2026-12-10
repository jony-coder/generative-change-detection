**ar**

| Model | Precision | Recall | F1 | Mean abs. delay | 90% PI coverage | CRPS |
|---|---|---|---|---|---|---|
| GLR (two-window Gaussian) | 0.89 | 0.72 | 0.80 | 2.9 | – | – |
| Local AR(4) (refit per window) | 0.74 | 0.83 | 0.78 | 2.2 | – | – |
| Linear-Gaussian (learned) | 0.55 | 0.46 | 0.50 | 3.4 | 0.90 | 0.376 |
| Normalizing flow (RealNVP) | 0.66 | 0.86 | 0.75 | 2.4 | 0.89 | 0.369 |
| Flow matching (energy score) | 0.64 | 0.50 | 0.56 | 2.2 | 0.86 | 0.372 |
