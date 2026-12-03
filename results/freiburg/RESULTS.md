# Stage 1 Freiburg results: Tmrt, seed 0

Source files: `results/freiburg/freiburg-*/metrics_*_tmrt.json` (U-Nets, copied from the HPC) and
`results/freiburg/lightgbm-s0/metrics.json` (LightGBM, run on the Mac). The figure is `comparison_tmrt_seed0.png`.

Every number is MAE in °C against SOLWEIG, computed per pixel with roof pixels masked, over daylight hours 06–17 UTC.
All models are scored on the same pixels: the `test` set has n = 30,268,332 pixels for both C4 and LightGBM.
Each model has one seed (seed 0).

The folders `physiheat-tmrt-*` and `schrodi-tmrt-fixed` are older **Delhi** runs that rsync copied along with the rest.
They are not part of this comparison.

## Test sets

| model | gets shadow? | test_space (new areas) | test_time (new hot days) | test (new areas + hot days) | test RMSE | test R² | ms/tile |
|---|---|---|---|---|---|---|---|
| C0 Schrodi baseline, 10 ep | no | 2.65 | 3.84 | 4.11 | 7.09 | 0.814 | 12 |
| C0 Schrodi baseline, 20 ep | no | 2.28 | 4.13 | 4.43 | 7.32 | 0.801 | 12 |
| C1 attention + CoordConv | no | 2.62 | 4.41 | 4.70 | 7.55 | 0.788 | 28 |
| C2 + FiLM weather | no | 1.46 | 2.41 | 2.52 | 5.73 | 0.878 | 29 |
| C3 + transformer bottleneck | no | 1.75 | 2.66 | 2.77 | 6.21 | 0.857 | 33 |
| **C4 + shadow + physics prior + composite loss** | yes | **0.74** | **0.89** | **0.88** | **1.20** | **0.995** | 33 |
| LightGBM (per pixel) | yes | 0.84 | 2.08 | 2.22 | 2.87 | 0.969 | — |

## `test` set breakdown

| model | sunlit | shaded | true Tmrt ≥ 60 °C | Schrodi 256 px protocol (L1) |
|---|---|---|---|---|
| C0, 10 ep | 4.50 | 3.70 | 3.65 | 4.59 |
| C0, 20 ep | 2.93 | 6.07 | 2.78 | 4.61 |
| C1 | 4.89 | 4.49 | 3.45 | 5.46 |
| C2 | 2.38 | 2.68 | 1.87 | 3.45 |
| C3 | 2.86 | 2.68 | 2.34 | 3.46 |
| C4 | 0.83 | 0.94 | 0.76 | 0.86 |
| LightGBM | 2.71 | 1.68 | — | — |

The "excluding 80 °C-capped pixels" column equals the "all" column for every model, because no Freiburg label reaches the cap.

## Conclusions

1. **C4, our physics-guided U-Net, is the best model on all three test sets.**
   - On `test` its MAE is 0.88 °C, against 4.11 °C for the Schrodi baseline (about 4.7× lower) and 2.22 °C for LightGBM.
   - Its RMSE drops from 5.7–7.6 °C to 1.2 °C. That means the large errors are gone, not only the average ones.
   - Its error stays at or below 1.14 °C in every hour.
2. **FiLM (C2) is the largest gain among the configs without shadow.**
   - It brings `test` MAE from 4.70 °C (C1) to 2.52 °C.
   - Feeding the weather in at every scale works better than adding it once at the bottleneck.
3. **Two steps on the ladder did not help:**
   - C1 is slightly worse than C0.
   - C3 is slightly worse than C2.
   - Both differences are 0.25–0.6 °C on a single seed. They may be noise, so the honest statement is "no measurable gain from attention or the transformer".
4. **Training C0 for 20 epochs improved validation (2.22 → 1.94) but not the heatwave test (4.11 → 4.43).**
   - The 20-epoch model over-predicts on the test days (bias +2.75 °C).
   - So C0's weakness is generalising to hotter days, not a lack of training.
5. **LightGBM does well on new areas but poorly on new hot days.**
   - On `test_space` it scores 0.84 °C, close to C4's 0.74.
   - On the held-out heatwave days it falls to 2.08–2.22 °C.
   - Tree models cannot extrapolate beyond the weather range they were trained on. C4 holds at 0.88–0.89 °C on those days.
6. **Our C0 does not reproduce the paper's 1.93 K.**
   - It scores 4.59 °C under Schrodi's own 256 px protocol.
   - This is expected given the differences in labels, days and hours listed in `docs/stage1_freiburg_guide.md`.
   - Compare C0 only against our other configs.

## Caveats a reviewer will raise

- **The shadow input is SOLWEIG's own shadow output for that hour** (`lab["shadow"]` in `src/physiheat/data/dataset.py`).
  - C4 and LightGBM receive it; C0–C3 do not.
  - Using C4 in practice therefore needs a shadow computation for each hour. That is the cheap, geometric part of SOLWEIG, but it is still a dependency.
  - The fair comparison for the physics contribution is **C4 against LightGBM**, since both get shadow. C4 still wins clearly on unseen days.
- **We cannot yet split C4's gain into its parts.** C4 adds shadow, the prior and the composite loss in one step. The planned ablations are `--no-shadow`, `--no-residual` and `--loss l1`.
- **Each model has one seed.** Runs with seeds 1 and 2 are needed to tell whether the small gaps (C0 vs C1, C2 vs C3) are real.
- **The optimisers differ.** C0 used Adam with exponential LR decay, batch 32 and width 64. C1–C4 used AdamW, batch 16 and width 32.
