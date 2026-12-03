# PhysiHeat: emulating street-level heat stress with physics-guided deep learning

**Team:** Soham, Pragya, Neeti (MSAI, Plaksha University) · **Period:** 22 Nov – Dec 2026 · **Status as of 3 Dec 2026:**
Stage 1 (Freiburg benchmark) trained and evaluated with seed 0. Stage 2 (Delhi) has results from our U-Net and two
baselines.

## Summary

PhysiHeat is a deep-learning emulator of pedestrian-level heat stress (mean radiant temperature, Tmrt, and the UTCI
thermal-comfort index). It learns from SOLWEIG, a physics model of sun, shade and radiation in streets. Once trained,
it predicts a neighbourhood's hourly heat map without re-running the physics.

**Headline result.** On the baseline's own Freiburg data, scored on unseen areas and held-out heatwave days:

- With **identical inputs**, our multi-scale FiLM U-Net (C2) cuts Tmrt error from **4.11 °C** (Schrodi et al. 2023,
  retrained) to **2.52 °C**, a 39 % reduction.
- Given the hourly shadow map and a physics prior as well, the model (C4) reaches **0.88 °C** (R² 0.995). That is
  2.5× lower than a LightGBM baseline given the same shadow input (2.22 °C).

## Research question

Can a physics-guided U-Net trained on SOLWEIG simulations predict street-level Tmrt and UTCI on areas and days it has
never seen, more accurately than a published baseline trained on the same data?

## Why the project has two stages

The course requires beating a published baseline **on that baseline's dataset**. No candidate paper publishes complete
training data, meaning inputs together with SOLWEIG labels:

| Paper | What is public |
| --- | --- |
| Schrodi et al. 2023 (NeurIPS), Tmrt U-Net, 1.93 K L1 | code only; data held back pending the city of Freiburg's permission |
| Briegel et al. 2023 / 2024 (HTC-NN, GMD) | Zenodo 7974307: all U-Net inputs for 173 Freiburg areas + hourly forcing 2019–2022; **no Tmrt labels**; DEM withheld |
| Paris NWP + U-Net (2026) | embargoed until Nov 2027 |
| Santander hybrid emulator (2026) | article PDF only |

- **Stage 1 (Freiburg):** the Briegel/Schrodi Freiburg inputs with Schrodi's own train/test areas, and SOLWEIG labels
  that we regenerate. We have asked the authors for their original labels.
- **Stage 2 (Delhi):** applies the pipeline to 24 Delhi neighbourhoods.

## Data

### Freiburg (Stage 1)

- Areas are 500 m × 500 m at 1 m (EPSG:25832).
  - **Test:** Schrodi et al.'s 5 test areas (new, medium and old residential, industrial, dense centre).
  - **Train:** 35 of their 56 training areas. The other 21 are not in the public archive.
  - **Validation:** 5 other archive areas.
- **Days:** May–September 2019–2022. 22 train / 3 val / 3 test; the test days are the 3 hottest (24 Jul 2019,
  31 Jul 2020, 4 Aug 2022), with a buffer day either side excluded. Hours 06–17 UTC.
- **Missing DEM:** estimated from the surrounding ground. On the one real DEM it has a 0.07 m mean absolute error under
  buildings.
- **Labels:** SOLWEIG (`solweig 0.1.0b104`), hourly Tmrt, shadow and UTCI: 9,240 training maps.

### Delhi (Stage 2)

- **24 tiles**, each 1 km × 1 km at 2 m, in 4 neighbourhood types:
  - dense low-rise (7);
  - planned green (6);
  - commercial (6);
  - high-rise (5).
- **Inputs:** Google Open Buildings 2.5D for buildings, Meta/WRI 1 m canopy height for trees, ERA5 hourly weather for
  April–June 2024.
- **Split:** tiles 15 train / 4 val / 5 test. Days 22 train / 3 val / 3 test; the test days are the 3 hottest
  (28, 29, 31 May). Hours 07–18 IST.
- **Labels:** SOLWEIG took 2.6–7.3 s per tile-day.

## Models

| Model | Inputs | Notes |
| --- | --- | --- |
| **C0: Schrodi et al. 2023** (paper baseline) | the paper's 16 channels; 9 raw weather values added at the bottleneck | line-for-line port of their network and optimiser (Adam 1e-3, exponential decay, batch 32), checked against their code; 3.29 M parameters |
| C1 | 14 layers + land-cover channels; weather at the bottleneck | + attention gates, CBAM, CoordConv |
| C2 | same as C1 | + FiLM: weather modulates features at every scale |
| C3 | same as C1 | + 2 transformer layers at the bottleneck |
| **C4** (ours, full) | + hourly shadow map | + residual on a sunlit/shaded physics prior (Tmrt ≈ Ta + 41.5 × K↓/1000 in sun, Ta + 1.8 in shade) + Huber, shadow-edge and heat-tail loss |
| LightGBM | per pixel: layers, shadow, weather | L1 objective, 400 rounds |

Building pixels are masked from every loss and metric, and normalisation and the prior are fitted on training data
only.

## Results: Freiburg, Tmrt (MAE °C; seed 0; same 30.3 M test pixels for every model)

| Model | Shadow input | New areas | New hot days | **New areas + hot days** | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| C0 Schrodi baseline, 10 ep | no | 2.65 | 3.84 | **4.11** | 7.09 | 0.814 |
| C0 Schrodi baseline, 20 ep | no | 2.28 | 4.13 | 4.43 | 7.32 | 0.801 |
| C1 attention + CoordConv | no | 2.62 | 4.41 | 4.70 | 7.55 | 0.788 |
| **C2 + FiLM** | no | **1.46** | **2.41** | **2.52** | 5.73 | 0.878 |
| C3 + transformer | no | 1.75 | 2.66 | 2.77 | 6.21 | 0.857 |
| LightGBM | yes | 0.84 | 2.08 | 2.22 | 2.87 | 0.969 |
| **C4 + shadow + physics prior** | yes | **0.74** | **0.89** | **0.88** | **1.20** | **0.995** |

### Findings

1. **We beat the baseline with identical inputs.** C2 has lower error than C0 on all three test sets: 2.52 vs 4.11,
   2.41 vs 3.84 and 1.46 vs 2.65 °C. The gap is far larger than the 0.3 °C between C0's two runs.
2. **Physics guidance gives the best model.**
   - C4 has the lowest error on every test set and at every hour (≤ 1.14 °C).
   - Its RMSE of 1.20 °C, against 5.7–7.6 °C for the other U-Nets, shows the large errors disappear, not just the
     average ones.
3. **It generalises to hotter days.** LightGBM almost matches C4 on new areas (0.84 vs 0.74 °C). On held-out heatwave
   days it degrades to 2.08 °C while C4 holds at 0.89 °C: tree models cannot extrapolate beyond the training weather.
4. **Weather conditioning matters most among the models without a shadow input.** FiLM at every scale (C2) beats
   adding weather once at the bottleneck (C1), 2.52 vs 4.70 °C.
5. **No measurable gain from attention (C1) or the transformer (C3)** in a single-seed run. Those differences are
   within run-to-run variation.
6. **Inference cost:** 12 ms per 500 × 500 tile for C0 and 33 ms for C4, on the HPC GPU.

## Results: Delhi (MAE °C; unseen tiles on unseen heatwave days)

| Model | Tmrt MAE · RMSE · R² | UTCI MAE · RMSE · R² |
| --- | --- | --- |
| LightGBM | 1.22 · 1.56 · 0.987 | 0.68 · 0.85 · 0.975 |
| Schrodi-style U-Net (earlier simplified version) | 2.80 · 4.57 · 0.892 | not run |
| PhysiHeat U-Net (shadow + FiLM + residual prior) | **0.59 · 0.77 · 0.997** | **0.29 · 0.37 · 0.995** |

- Hourly Tmrt MAE of the PhysiHeat U-Net stays at 0.49–0.72 °C throughout the day.
- In both cities, most error comes from unseen weather, not unseen places.
  - **Delhi:** 0.48 °C on new tiles vs 0.60 °C on new days.
  - **Freiburg (C4):** 0.74 vs 0.89 °C.

## Limitations

- **Single seed.** All results come from seed 0, and differences below ~0.5 °C (C0 vs C1, C2 vs C3) are not
  interpreted.
- **Unmatched training budgets.**
  - C1–C4 used AdamW, batch 16, 20 epochs (about 11.5k updates).
  - C0 used its paper's Adam setup, batch 32, 10 and 20 epochs (about 2.9k–5.8k updates).
  - C0's longer run improved validation error but not test error (4.11 → 4.43 °C).
- **Different output scaling.** C1–C3 predict Tmrt directly in °C, while C0 rescales its output with training
  statistics. This slows our models' early training and, if anything, disadvantages them.
- **Shadow input.** C4 and LightGBM receive SOLWEIG's hourly shadow map, so they rely on SOLWEIG's shadow-casting step
  at inference time. Their gains cannot be fully separated from that input, and C4's three additions (shadow, prior,
  composite loss) were not ablated separately.
- **The paper's 1.93 K is not reproduced.** Our retrained baseline scores 4.59 °C under Schrodi et al.'s 256 px
  protocol. Likely reasons:
  - our labels were regenerated with a newer SOLWEIG;
  - the DEM was estimated;
  - 21 of their 56 training areas are missing from the public archive;
  - our test covers daylight hours on heatwave days rather than all hours.
- **The Delhi Schrodi figure comes from an earlier simplified network,** not the faithful port.
- **Labels are simulations, not measurements.** The models emulate SOLWEIG and inherit its assumptions:
  - one air temperature, humidity and wind value per tile;
  - trees cool through shade only;
  - flat ground in Delhi;
  - building and canopy heights are themselves model estimates.

## Pitfalls we found and guarded against

1. **Trees casting no shade.** SOLWEIG silently ignores canopy flagged as absolute height. Every run now asserts
   canopy shade at midday; this caught two faulty batches.
2. **A 30-minute sun offset** in ERA5 timing caused 1.4–6.2 °C mean Tmrt error per pixel. It is fixed and
   unit-tested.
3. **Leakage.** Splits are by whole area and whole day, with buffer days around the test heatwaves.

## Future work

- Seeds 1–2.
- Compute-matched baseline training.
- A C4 `--no-shadow` ablation.
- Tree-planting scenarios in Delhi (predicted vs simulated change in heat stress).
- A Streamlit dashboard, marked as not an official heat-warning system.

*Sources: `results/freiburg/` (metrics JSON, logs, `RESULTS.md`), `outputs/models/runs/` (Delhi),
`configs/splits*.yaml`, `configs/preprocess.yaml`, `docs/stage1_freiburg_guide.md`.*
