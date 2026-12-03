# Stage 1 Freiburg, Tmrt: mean ± sd over seeds

Made by `scripts/12_aggregate_seeds.py` from `results/freiburg`. MAE in °C against SOLWEIG, roofs masked, daylight hours. sd is the sample standard deviation over seeds; a single value means one seed.

| variant | seeds | test_space MAE | test_time MAE | **test MAE** | test RMSE | test R² |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 0 | 2.65 | 3.84 | **4.11** | 7.09 | 0.814 |
| C0 ep20 | 0 | 2.28 | 4.13 | **4.43** | 7.32 | 0.801 |
| C1 | 0 | 2.62 | 4.41 | **4.70** | 7.55 | 0.788 |
| C2 | 0 | 1.46 | 2.41 | **2.52** | 5.73 | 0.878 |
| C3 | 0 | 1.75 | 2.66 | **2.77** | 6.21 | 0.857 |
| C4 | 0 | 0.74 | 0.89 | **0.88** | 1.20 | 0.995 |
| LightGBM | 0 | 0.84 | 2.08 | **2.22** | 2.87 | 0.969 |

## Per-hour consistency (`test` cell)

- C2 vs C0: the worst C2 seed beats the best C0 seed in 12 of 12 test hours.
- C2 vs C0 ep20: the worst C2 seed beats the best C0 ep20 seed in 12 of 12 test hours.

## Runs used

- C0: freiburg-C0-s0-20261202-233241
- C0 ep20: freiburg-C0-s0-20261203-002712
- C1: freiburg-C1-s0-20261203-024134
- C2: freiburg-C2-s0-20261203-033340
- C3: freiburg-C3-s0-20261203-042812
- C4: freiburg-C4-s0-20261203-052948
- LightGBM: lightgbm-s0
