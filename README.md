# PhysiHeat

**A physics-guided deep-learning emulator of street-level heat stress.**

PhysiHeat predicts hourly maps of pedestrian-level **mean radiant temperature (Tmrt)** and the **UTCI** thermal-comfort
index for a whole neighbourhood. It learns from **SOLWEIG**, a physics model of sun, shade and radiation in streets.
Once trained, it produces a map in milliseconds, so many tree-planting layouts can be compared and the best ones
checked with SOLWEIG.

MSAI deep-learning course project, Plaksha University. Team: Soham, Pragya and Neeti.

> **Disclaimer.** PhysiHeat is a research emulator of a physics simulation. It is not an official heat-warning system,
> and its maps are not measurements.

---

## The task

```
map layers of a 500 m × 500 m area ─┐
  (building and tree heights, walls, │
   sky-view factors, land cover)     ├──►  U-Net  ──►  Tmrt (°C) at every pixel, for that hour
weather for one hour ────────────────┘
  (air temp., humidity, sunlight, wind,
   rain, pressure, sun position)
```

- Every label comes from a SOLWEIG run, so every model here is an emulator of SOLWEIG and inherits its assumptions.
- Roof pixels are masked from every loss and metric, because pedestrians do not walk on roofs.

## Results (Stage 1: Freiburg benchmark)

We compare against **Schrodi et al. (NeurIPS 2023)**, a U-Net that emulates SOLWEIG Tmrt for Freiburg. Their network
is retrained on our labels as Config 0. The data, splits and metrics are the same for every model.

The main test set is `test`: **areas no model saw in training, on the 3 hottest held-out days.** The values are Tmrt
MAE in °C against SOLWEIG, roofs masked, over 12 daylight hours. "± sd" is over seeds 0, 1 and 2; a single value
means one seed. RMSE and R² are means over the seeds.

| Model | Gets shadow map? | Seeds | New areas | New hot days | **New areas + hot days** | RMSE | R² |
|---|---|---|---|---|---|---|---|
| C0: Schrodi et al. baseline | no | 3 | 2.43 ± 0.18 | 3.79 ± 0.08 | **4.08 ± 0.12** | 6.94 | 0.821 |
| C0, matched updates (batch 16, 20 epochs) | no | 1 | 2.13 | 3.16 | 3.29 | 6.47 | 0.845 |
| C1: + attention gates, CBAM, CoordConv | no | 1 | 2.62 | 4.41 | 4.70 | 7.55 | 0.788 |
| **C2: + multi-scale FiLM weather** | no | 3 | 1.46 ± 0.03 | 2.40 ± 0.07 | **2.54 ± 0.10** | 5.95 | 0.869 |
| C3: + transformer bottleneck | no | 1 | 1.75 | 2.66 | 2.77 | 6.21 | 0.857 |
| LightGBM, per pixel | yes | 1 | 0.84 | 2.08 | 2.22 | 2.87 | 0.969 |
| **C4: + shadow, physics prior, composite loss** | yes | 3 | 0.78 ± 0.04 | 0.87 ± 0.03 | **0.89 ± 0.02** | 1.20 | 0.995 |
| C4 without shadow (and so without the prior) | no | 1 | 1.82 | 3.16 | 3.46 | 7.39 | 0.798 |

Source: `results/freiburg/RESULTS_seeds.md`, made by `scripts/12_aggregate_seeds.py` from the metrics JSON of each run.

**How to read it:**

1. **Same inputs, better model.** C2 sees exactly what the baseline sees and cuts its error from 4.08 to 2.54 °C. Its
   worst seed beats the baseline's best seed in all 12 test hours, and it also beats the matched-update baseline
   (3.29 °C).
2. **Physics guidance gives the best model.** C4 reaches 0.89 °C, 2.5× lower than LightGBM (2.22 °C), the other model
   that gets the shadow map. LightGBM is close on new areas (0.84 vs 0.78 °C) but degrades on hotter days, because
   tree models cannot extrapolate beyond the training weather.
3. **The shadow map is the key ingredient.** Without the shadow input and the prior built from it, C4 falls back to
   3.46 °C, and it is worse in all 12 test hours.
4. **Attention (C1) and the transformer (C3) gave no measurable gain** (one seed each).
5. **Inference** takes 12 ms (C0) and 33 ms (C4) per 500 × 500 tile on the HPC GPU. SOLWEIG was not timed on the same
   hardware, so we claim no speed-up factor.

C4 is not presented as "beating the baseline by 4.6×": it receives SOLWEIG's own hourly shadow map, which C0 does not.
The like-for-like claims are C2 vs C0 and C4 vs LightGBM.

![SOLWEIG truth and the C0, C2 and C4 predictions for a held-out area on the hottest test day](results/freiburg/heatmaps/tmrt_409500_5316500_2022-08-04.png)

*Held-out test area 409500_5316500 on 4 Aug 2022, at 09:00, 13:00 and 17:00 local time. Columns: SOLWEIG, then C0, C2
and C4 (seed 0) with each hour's MAE, then C4 minus SOLWEIG. Roofs are grey (masked).*

Per-hour, sunlit/shaded and heat-tail (Tmrt ≥ 60 °C) breakdowns are in `results/freiburg/RESULTS.md` and in each
run's `metrics_*.json`.

## Two stages

The course asks us to beat a published baseline on that baseline's own dataset. No candidate paper publishes complete
training data (inputs together with SOLWEIG labels), so the project has two stages.

| | Stage 1: Freiburg (benchmark) | Stage 2: Delhi (application) |
|---|---|---|
| Purpose | Reproduce and beat the baseline on its own city and test areas | Apply the pipeline to Delhi neighbourhoods and tree scenarios |
| Inputs | HTC-NN archive (Briegel et al. 2024, Zenodo 7974307): DSM, vegetation, land cover, walls, sky-view factors | Google Open Buildings 2.5D (building heights), Meta/WRI 1 m canopy height (trees) |
| Weather | Hourly forcing from the archive, 2019–2022, UTC | ERA5 hourly reanalysis, April–June 2024, converted to IST |
| Grid | 500 m × 500 m areas at 1 m (EPSG:25832) | 1 km × 1 km tiles at 2 m (EPSG:32643) |
| Areas | 35 train / 5 val / 5 test (Schrodi et al.'s own test areas) | 24 tiles in 4 neighbourhood types: 15 train / 4 val / 5 test |
| Days | 22 train / 3 val / 3 test (hottest: 24 Jul 2019, 31 Jul 2020, 4 Aug 2022) | 22 train / 3 val / 3 test (hottest: 28, 29, 31 May 2024) |
| Hours | 06–17 UTC | 07–18 IST |
| Labels | Regenerated with SOLWEIG (the archive has none): 12,180 hourly maps | Generated with SOLWEIG |
| Splits file | `configs/splits_freiburg.yaml` | `configs/splits.yaml` |
| Status | Trained and evaluated, 3 seeds for C0, C2 and C4 | Pipeline and labels done; preliminary single-seed results in `docs/project_description.md` |

**Splits.** Whole areas and whole days are held out, never random pixels or patches. The test days are the hottest
in each period, with a buffer day either side kept out of training. Three test cells are scored:

- `test_space`: new areas on training-period weather;
- `test_time`: training areas on the held-out hot days;
- `test`: new areas on the held-out hot days (the headline).

Normalisation statistics and the physics-prior coefficients are fitted on training data only, and a check stops
training if a test area or day appears in the training set.

## Models

All U-Nets are trained by `scripts/09_train_unet.py`. Each rung of the ladder (`configs/model_ladder.yaml`) keeps
everything before it and adds one idea.

| Config | What it adds | Code |
|---|---|---|
| C0 | Baseline: Schrodi et al.'s ConvEncoderDecoder, ported line for line, with their 16 input channels and optimiser. The 9 weather values are added once, at the bottleneck. | `src/physiheat/models/schrodi_network.py` |
| C1 | Attention gates on the skips, CBAM on every block, CoordConv | `src/physiheat/models/physiheat_unet.py` |
| C2 | Multi-scale FiLM: the weather scales and shifts features at all 7 levels | same |
| C3 | Two self-attention layers at the 1/8-resolution bottleneck | same |
| C4 | Hourly shadow channel; the network predicts a **residual** on a sunlit/shaded Tmrt prior; Huber + shadow-edge gradient + heat-tail loss | same, plus `src/physiheat/models/physics_prior.py` |
| LightGBM | Per-pixel gradient boosting on the map layers, the shadow map and the weather | `src/physiheat/models/lightgbm_baseline.py`, `scripts/08_train_lightgbm.py` |

The C4 prior is `Tmrt ≈ Ta + s · a · K↓/1000 + (1 − s) · b`, where `s` is the shadow value (1 = sun, 0 = shade) and
`K↓` the global radiation in W/m². Both coefficients are fitted on training maps; in Freiburg `a` ≈ 41.5 °C per
kW/m² and `b` ≈ 1.8 °C. The network only learns the correction, for effects such as wall reflections, sky view and
surface type.

C4 ablations are flags of the trainer: `--no-shadow`, `--no-residual`, `--loss l1`, `--no-film`, `--transformer 0`.

## Getting started

### Requirements

- Python **3.11, 3.12 or 3.13** (`solweig` requires `>=3.11,<3.14`).
- `solweig` ships wheels for Linux (x86-64, ARM64), macOS on Apple Silicon and Windows x64. There is no wheel for
  Intel Macs; building it there needs a Rust toolchain. The version is pinned (`solweig==0.1.0b104`, a beta).
- If the repo sits in an iCloud-synced folder (such as the macOS Desktop), keep the virtual environment and the data
  **outside** it. macOS evicts synced files to placeholders, which made imports hang and corrupted git packs.

### Install and run the smoke test

The installation demo needs no accounts and no downloads. It builds a synthetic Delhi-style tile, runs SOLWEIG with and
without street trees, checks that the trees cast shade, and saves a preview figure.

```bash
python3 -m venv ~/.venvs/physiheat
source ~/.venvs/physiheat/bin/activate
pip install -r requirements-demo.txt
python demo/smoke_test.py          # ends with "SMOKE TEST PASSED"
python -m pytest -q tests          # tests that need real data are skipped without it
```

The preview is saved to `outputs/demo/smoke_test_preview.png`. For the full stack (LightGBM, PyTorch, scikit-learn),
install `requirements.txt` instead. On a CUDA machine, install the matching PyTorch build first.

### Configuration

- `PHYSIHEAT_DOMAIN=delhi|freiburg` picks the study domain for every script (default `delhi`).
- `PHYSIHEAT_DATA` sets where the Freiburg inputs, labels and cache live (default `~/physiheat-data`). Delhi data
  stays in the repo's gitignored `data/` and `outputs/` folders.
- Credentials stay outside the repo and are never committed: the CDS token in `~/.cdsapirc` and the Earth Engine
  service-account key in `~/.config/physiheat/ee-key.json` (or the path in `EE_KEY_FILE`).

## Reproducing the results

### Stage 1: Freiburg

Download the HTC-NN data archive (Zenodo 7974307) first. `docs/stage1_freiburg_guide.md` has the full procedure.

```bash
export PHYSIHEAT_DOMAIN=freiburg HTCNN_ARCHIVE=~/Downloads/HTC-NN_data

python scripts/10_freiburg_prepare.py --archive "$HTCNN_ARCHIVE"   # inputs, estimated DEM, forcing table (reuses the split)
python scripts/11_freiburg_labels.py --cells train val test test_space test_time   # SOLWEIG labels (~45 min on an Apple GPU)
python scripts/06_check_dataset.py --root ~/physiheat-data/outputs/solweig_freiburg \
       --weather data/processed/freiburg_forcing.csv                # must print DATASET CHECK PASSED

# training (on the HPC; see below)
python scripts/09_train_unet.py --config C4 --seed 0 --outdir <run-folder>
python scripts/08_train_lightgbm.py --root ~/physiheat-data/outputs/solweig_freiburg \
       --weather data/processed/freiburg_forcing.csv --outdir <run-folder>

# after copying the runs into results/freiburg/
python scripts/12_aggregate_seeds.py        # writes results/freiburg/RESULTS_seeds.md
python scripts/13_export_heatmaps.py --runs results/freiburg/<C0-run> results/freiburg/<C4-run>   # needs each run's best.pt
```

### Stage 2: Delhi

The numbered scripts form the pipeline. Scripts 01–03 need the HiTIC file, an Earth Engine project and a CDS account.

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_hitic_inspect.py` | Crops the HiTIC-India monthly heat-index file to Delhi (context for choosing hot tiles) |
| 2 | `scripts/02_gee_export_tile.py <tile> <lat> <lon>` | Exports aligned building-height (DSM) and canopy-height (CDSM) rasters for one tile from Earth Engine |
| 3 | `scripts/03_era5_weather.py` | Downloads ERA5 for April–June and converts it to a SOLWEIG weather table in IST |
| 4 | `scripts/export_weather_sun.py` | Adds sun angles to the weather table, so training machines do not need `solweig` |
| 5 | `scripts/07_run_split.py --splits train val test` | Runs SOLWEIG for every tile × day in the splits; every run checks that trees cast shade |
| 6 | `scripts/06_check_dataset.py` | Checks coverage, leakage, shapes and value ranges of the labels |
| 7 | `scripts/08_train_lightgbm.py`, `scripts/09_train_unet.py` | Train and evaluate the models on the held-out cells |

Tiles are listed in `configs/tiles.yaml` and preprocessing decisions in `configs/preprocess.yaml`. The checks behind
them are in `docs/prep/`, and the variable names and units read from the real files are in `docs/data_dictionary.md`.

### Training on the Plaksha HPC

Training runs on the cluster, not on a laptop. `docs/hpc_runbook.md` covers setup, and
`docs/stage1_freiburg_guide.md` lists the Freiburg jobs. In outline:

```bash
# laptop, from the repo root (the sync streams the committed HEAD, so commit first)
DOMAIN=freiburg bash scripts/cluster/sync_to_hpc.sh <hpc-user>

# cluster, in ~/physiheat (PyTorch comes from the cluster module; see requirements-hpc.txt)
sbatch scripts/cluster/job_train_freiburg.sh C4 0          # config, seed
sbatch scripts/cluster/job_lightgbm_freiburg.sh
```

Each run writes `best.pt`, `norm.json` and `metrics_*.json` to `~/physiheat-runs/<run>/`. Checkpoints (`*.pt`) are
gitignored; the metrics and normalisation files are copied into `results/freiburg/`.

## Repository layout

```
physiheat/
├── AGENTS.md                  full project brief, conventions and known traps
├── configs/                   tiles, splits (Delhi and Freiburg), preprocessing decisions, model ladder
├── demo/smoke_test.py         installation demo
├── docs/                      Stage 1 guide, HPC runbook, data dictionary, project description, presentation script
├── results/freiburg/          metrics JSON per run, RESULTS.md, RESULTS_seeds.md, heat-map figures, job logs
├── scripts/                   numbered pipeline steps 01–13; cluster/ (Slurm jobs, sync); review/ (prep checks)
├── src/physiheat/
│   ├── config.py              paths, domain switch, tile list and split loading
│   ├── data/                  dataset builder (patches that never cross a split), Freiburg inputs
│   ├── physics/               SOLWEIG runner with the tree-shade guard, ERA5 weather and sun angles
│   ├── models/                Schrodi port, our U-Net family, physics prior, LightGBM
│   └── evaluation/            masked metrics shared by every model
└── tests/                     leakage, alignment, time conventions, metrics, model shapes and overfit checks
```

`data/` and `outputs/` hold raw inputs, labels and checkpoints. They are gitignored and never committed.

## Pitfalls the code guards against

- **Trees casting no shade.** With `cdsm_relative=False`, SOLWEIG runs without error but ignores canopy that is stored
  as height above ground. Every SOLWEIG run checks that canopy of 5 m or more is shaded at 09:00, and this caught
  faulty batches. The check uses the morning sun because Delhi's noon sun in May–June is almost overhead.
- **A 30-minute sun offset.** The Delhi weather table stamps each hour at its middle, but SOLWEIG expects the end of
  the interval, so the runner adds 30 minutes. Without it the sun was half an hour early, which gave 1.4–6.2 °C mean
  Tmrt error per pixel. The fix is unit-tested.
- **Leakage.** Splits are by whole area and whole day, with buffer days around the test heatwaves. Normalisation is fit
  on training data only.

## Limitations

- **Labels are simulations, not measurements.** SOLWEIG uses one air temperature, humidity and wind speed per tile, so
  trees cool only through shade (no evapotranspiration). Delhi assumes flat ground, and its building and canopy heights
  are themselves model estimates.
- **C4 and LightGBM need SOLWEIG's shadow map for each hour** at inference time. This is SOLWEIG's geometric step, not
  its radiation balance, but it is still a dependency, and its run time was not measured separately.
- **C4's gain is not split into its parts.** The no-shadow run removes both the shadow channel and the prior, and the
  composite loss has not been tested separately.
- **Some rows have one seed** (C1, C3, LightGBM, C4 without shadow, the longer C0 runs). Differences below about
  0.5 °C between those rows are not interpreted.
- **The paper's 1.93 K is not reproduced.** Our seed-0 C0 scores 4.59 °C under Schrodi et al.'s own 256 px protocol. The
  labels come from a newer SOLWEIG, the DEM is estimated, 21 of their 56 training areas are not public, and our test
  covers daylight hours on heatwave days. Compare C0 only with the other configs on our split.
- **Training recipes differ.** C0 keeps its paper's optimiser (Adam, batch 32); C1–C4 share AdamW, batch 16, 20
  epochs. The matched-update C0 row narrows this gap.

The deviations from the original Schrodi setup are listed in `docs/stage1_freiburg_guide.md`.

## Not done yet

- Tree-planting scenarios in Delhi, comparing predicted and simulated changes in heat stress.
- Seeds 1 and 2 for C1, C3, LightGBM and the ablations.
- A Streamlit dashboard and a cool-centre access analysis. Any dashboard must state that it is not an official
  heat-warning system.

## Data and references

| Source | Used for | Licence or access |
|---|---|---|
| Briegel et al. 2024, HTC-NN data, Zenodo 7974307 | Freiburg inputs and forcing | as stated on the Zenodo record |
| Google Open Buildings 2.5D Temporal | Delhi building heights | CC-BY 4.0 or ODbL, via Earth Engine |
| Meta/WRI High Resolution Canopy Height Maps v1 | Delhi tree canopy height | CC-BY 4.0 |
| ERA5 hourly single levels (Copernicus CDS) | Delhi weather | Copernicus licence, free CDS account |
| HiTIC-India, doi:10.5281/zenodo.18510626 | Choosing hot Delhi tiles (context only) | CC-BY 4.0 |
| SOLWEIG (`solweig` 0.1.0b104) | All labels | PyPI |

- Schrodi, S. et al. *Climate-sensitive Urban Planning through Optimization of Tree Placements.* NeurIPS 2023.
  Code: https://github.com/lmb-freiburg/tree-planting (MIT).
- Briegel, F. et al. U-Net emulator of SOLWEIG for long-term thermal comfort. *Urban Climate* 47, 2023.
- Briegel, F. et al. HTC-NN, *Geoscientific Model Development*, 2024. Code: doi:10.5281/zenodo.7974472; data:
  doi:10.5281/zenodo.7974307.
- Perez, E. et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018.
