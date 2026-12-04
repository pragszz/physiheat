# Stage 1 Freiburg, Tmrt: mean ± sd over seeds

Made by `scripts/12_aggregate_seeds.py` from `results/freiburg`. MAE in °C against SOLWEIG, roofs masked, daylight hours. sd is the sample standard deviation over seeds; a single value means one seed.

| variant | seeds | test_space MAE | test_time MAE | **test MAE** | test RMSE | test R² |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 0,1,2 | 2.43 ± 0.18 | 3.79 ± 0.08 | **4.08 ± 0.12** | 6.94 ± 0.18 | 0.821 ± 0.009 |
| C0 bs16 ep20 | 0 | 2.13 | 3.16 | **3.29** | 6.47 | 0.845 |
| C0 ep20 | 0 | 2.28 | 4.13 | **4.43** | 7.32 | 0.801 |
| C1 | 0 | 2.62 | 4.41 | **4.70** | 7.55 | 0.788 |
| C2 | 0,1,2 | 1.46 ± 0.03 | 2.40 ± 0.07 | **2.54 ± 0.10** | 5.95 ± 0.19 | 0.869 ± 0.008 |
| C3 | 0 | 1.75 | 2.66 | **2.77** | 6.21 | 0.857 |
| C4 | 0,1,2 | 0.78 ± 0.04 | 0.87 ± 0.03 | **0.89 ± 0.02** | 1.20 ± 0.02 | 0.995 ± 0.000 |
| C4 no-shadow | 0 | 1.82 | 3.16 | **3.46** | 7.39 | 0.798 |
| LightGBM | 0 | 0.84 | 2.08 | **2.22** | 2.87 | 0.969 |

## Per-hour consistency (`test` cell)

- C2 vs C0: the worst C2 seed beats the best C0 seed in 12 of 12 test hours.
- C2 vs C0 ep20: the worst C2 seed beats the best C0 ep20 seed in 12 of 12 test hours.
- C2 vs C0 bs16 ep20: the worst C2 seed beats the best C0 bs16 ep20 seed in 12 of 12 test hours.
- C4 vs C4 no-shadow: the worst C4 seed beats the best C4 no-shadow seed in 12 of 12 test hours.

## Runs used

- C0: freiburg-C0-s0-20261202-233241, freiburg-C0-s1-20261203-222256, freiburg-C0-s2-20261203-230005
- C0 bs16 ep20: freiburg-C0-s0-bs16-ep20
- C0 ep20: freiburg-C0-s0-20261203-002712
- C1: freiburg-C1-s0-20261203-024134
- C2: freiburg-C2-s0-20261203-033340, freiburg-C2-s1-20261204-083851, freiburg-C2-s2-20261204-035452
- C3: freiburg-C3-s0-20261203-042812
- C4: freiburg-C4-s0-20261203-052948, freiburg-C4-s1-20261204-063139, freiburg-C4-s2-20261204-073510
- C4 no-shadow: freiburg-C4-s0-noshadow
- LightGBM: lightgbm-s0
