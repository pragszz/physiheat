# AGENTS.md — PhysiHeat

Context file for coding agents working in this repository. Read all of it before writing code. The human team is **Soham, Pragya and Neeti** (MSAI, Plaksha University). Working period: **22–29 November 2026**. Rename this file to `CLAUDE.md` if your tool expects that name.

---

## 0. FIRST TASK: run the installation demo (must pass before anything else)

The demo needs no accounts and no downloads. It builds a synthetic Delhi-style tile, runs the SOLWEIG physics model with and without street trees, checks that trees really cast shade, and saves a preview figure.

1. Create the files listed in **Appendix A** exactly as given (`requirements-demo.txt`, `.gitignore`, `demo/smoke_test.py`, `scripts/01–04`, `tests/test_era5_weather.py`).
2. Run:

```bash
python3 --version            # must be 3.11, 3.12 or 3.13 (solweig requires >=3.11,<3.14)
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-demo.txt
python demo/smoke_test.py
python -m pytest -q tests
```

3. Expected output (timings vary by machine; numbers should be close):

```
baseline  SOLWEIG run: ~2-4 s
trees     SOLWEIG run: ~2-4 s
Tmrt 2 pm, open sun vs shade: 73.4 vs 54.7 °C
Avenue-tree scenario, road mean change at 2 pm: Tmrt -7.4 °C, UTCI -1.8 °C
Preview saved to outputs/demo/smoke_test_preview.png
SMOKE TEST PASSED
...
1 passed
```

4. Open `outputs/demo/smoke_test_preview.png`. It should show five panels: building heights, canopy heights, baseline Tmrt, Tmrt with avenue trees, and the difference (dark blue dots of strong cooling under the new trees).

If the demo fails, fix the environment first. Do not work around a failing tree-shade assertion: it guards against the most dangerous silent bug in this project (see §8).

Platform notes: `solweig` ships wheels for Linux (x86-64, ARM64), macOS Apple Silicon and Windows x64. There is **no Intel-Mac wheel**; building from source there needs a Rust toolchain. The package is a beta (`0.1.0b104`, released 20 Nov 2026), so keep the version pinned.

---

## 1. What the project is

**One line:** a deep-learning model of street-level outdoor heat stress for Delhi, trained on physics simulations (SOLWEIG), compared against published deep-learning baselines, and used to test heat interventions (street trees; cool centres as an exposure analysis).

**Course requirement:** train a deep learning model and compare it with an existing baseline from a research paper.

**Research question:** can a physics-guided U-Net trained on SOLWEIG simulations of Delhi neighbourhoods predict pedestrian-level mean radiant temperature (Tmrt) and UTCI on neighbourhoods and days it has never seen, more accurately than published baselines retrained on the same data? And does it predict the **change** in heat stress when street trees are added (the number a planner needs), not just absolute values?

**Why Delhi:** a specific city makes the output realistic and usable. Open inputs exist for it (building heights, 1 m tree canopy, hourly reanalysis weather), and its policy is directly relevant: the Delhi Heat Action Plan 2025 proposes cooling centres in dense areas, especially near footpaths and slums, plus more tree cover and cool roofs.

**What we deliberately do NOT do (decided after investigation, do not reintroduce):**
- **HiTIC-India is not the prediction target.** Its public Zenodo record has only monthly means (one ~2.1 GB NetCDF per index, 2003–2020) and two January 2003 sample days; the ~7 TB daily data is not public. It has no UTCI. It is itself a LightGBM downscaling of ERA5 (aggregated back to the ERA5 grid it matches ERA5 at R² ≈ 0.99), so training a model on it would mostly relearn their model. We use it only as city-scale context for choosing hotspot tiles.
- **No 6–24 h forecasting.**
- **No Transformer/ConvLSTM zoo.** Two baselines from papers, one classical baseline, one model of ours.
- **The dashboard is not an official heat-warning system** and must say so.

---

## 2. System overview

```
 Open Buildings 2.5D ──┐                        ┌── ERA5 hourly weather (Delhi point, IST)
 (building heights)    │                        │
                       ├─► aligned 2 m tiles ───┼─► SOLWEIG ──► hourly Tmrt / UTCI / shadow maps  (= labels)
 Meta/WRI canopy ──────┘   (EPSG:32643)         │        ▲
 (tree heights)                                 │        └── tree-variant canopies (data augmentation + scenarios)
                                                │
 HiTIC-India monthly HI (1 km) ──► pick hotspot neighbourhoods (context only)

 labels + inputs ──► LightGBM (classical) | Schrodi-2023 U-Net (paper baseline) | physics-guided U-Net (ours)
                 ──► evaluation on held-out tiles + held-out days + tree-scenario deltas
                 ──► Streamlit dashboard (+ cool-centre access layer from WorldPop + OSM)
```

---

## 3. Data sources

| Layer | Source | Access | Notes |
|---|---|---|---|
| Building heights | Google Open Buildings 2.5D Temporal, `GOOGLE/Research/open-buildings-temporal/v1` | Earth Engine (`scripts/02`) | Bands `building_height` (m above terrain, 0–100), `building_presence` (uncalibrated confidence, threshold only), `building_fractional_count`. Annual 2016–2023. Effective resolution 4 m (stored at 0.5 m). CC-BY 4.0 or ODbL. |
| Tree canopy height | Meta/WRI High Resolution Canopy Height Maps v1, `projects/meta-forest-monitoring-okw37/assets/CanopyHeight` | Earth Engine (`scripts/02`), or AWS `s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/` (no account) | 1 m, height above ground, single snapshot, ~2.8 m MAE claimed. A v2 (DINOv3) exists on AWS under `forests/v2/`. CC-BY 4.0. |
| Weather | ERA5 hourly single levels, `reanalysis-era5-single-levels` | Copernicus CDS API (`scripts/03`), free account + licence acceptance | ~0.25° grid, UTC. Use one Delhi point per run. Download all of Apr–Jun (one request per month). `scripts/03` also derives wind direction (from u10/v10) and rain (`total_precipitation`), which the Schrodi baseline takes as inputs. |
| City context | HiTIC-India, doi:10.5281/zenodo.18510626 | Manual download | Monthly means, 1 km, EPSG:4326, NetCDF. Units not stated on the record: read `attrs`. Use `HI` (and maybe `SWBGT`) only. |
| Population (cool centres) | WorldPop | worldpop.org | Optional, phase 6. |
| Street network, POIs (cool centres) | OpenStreetMap | osmnx / Overpass | Optional, phase 6. |
| Station check (optional) | CPCB/DPCC CAAQMS met sensors (AT, RH, SR, WS); a cleaned 6-station hourly Delhi set for June 2018–Oct 2019 is on Mendeley Data (doi:10.17632/bzhzr9b64v.1) | Manual | Sanity check of ERA5 forcing only. |

Credentials (Earth Engine project ID, `~/.cdsapirc`) are provided by the humans. Never ask them to paste secrets into code; never commit them.

---

## 4. Models and baselines

All models are trained and evaluated on **the same Delhi SOLWEIG dataset and the same splits**. Never compare our Delhi numbers with numbers reported for Freiburg or Philadelphia.

1. **Classical baseline: per-pixel LightGBM.** Features per pixel: building height, canopy height, sky view factor(s), wall height/aspect (from SOLWEIG preprocessing cache), shadow at that hour, sun altitude/azimuth, Ta, RH, global radiation, wind. Target: Tmrt (and UTCI).
2. **Paper baseline (primary): Schrodi et al., "Climate-sensitive Urban Planning through Optimization of Tree Placements", NeurIPS 2023.** Code: https://github.com/lmb-freiburg/tree-planting (MIT; `train_tmrt.py`). No data or weights released, so retrain their Tmrt U-Net on our data with their input set, as read from their code (`utilities.py`, `train_tmrt.py --without_aveg`, 16 spatial channels): spatial = DEM (`r.DEM`, all zeros for us under the flat-ground assumption), ground+building DSM (`r.DSM.GB`), vegetation DSM (`r.DSM.V`), wall height (`r.WH`), wall aspect (`r.WA`), SVF maps and **land cover** (see below); temporal = `Ta, Wind, Wd, Kdown, rain, RH, press, ElevationAngle, AzimuthAngle`. **Land cover (confirmed 24 Nov; an earlier edit wrongly said there is none):** the paper lists a "land cover class map" and the code reads it as one channel of class codes (`LCC_INDEX = 3`; 1 = paved, 5 = grass, per code comments). **Our deviation (option A, Neeti, 24 Nov):** no land-cover dataset; derive the channel as building pixels (DSM > 0) = 2, everything else = 1 (paved). Code 2 for buildings is assumed from the UMEP standard. It is a **network input only: never pass it to SOLWEIG**, whose codes differ (0 = paved, 1 = asphalt) and whose runs here use default ground. State this deviation in the report. `Wd` and `rain` come from `scripts/03`; sun angles from SOLWEIG/pvlib. Their code lists 56 train / 5 test tiles of 500 m (an earlier edit said 13 test). Reported: 1.93 K L1 vs SOLWEIG in Freiburg, 1 m pixels, 500 m tiles.
3. **Paper baseline (secondary / transfer test): Briegel et al. 2023 (Urban Climate 47, U-Net SOLWEIG emulator, 2.4 K MAE) and HTC-NN (GMD 2024).** HTC-NN code: doi:10.5281/zenodo.7974472; data: doi:10.5281/zenodo.7974307. Optional experiment: zero-shot Freiburg-trained model on Delhi vs Delhi-trained.
4. **Cited, not reproduced: GSM-UTCI (arXiv 2507.23000, 2025).** FiLM-conditioned model of SOLWEIG UTCI at 1 m, R² 0.915, MAE 0.41 °C, Philadelphia. No code found. We borrow the FiLM idea.
5. **Ours: physics-guided U-Net.**
   - Inputs: building height, canopy height, SVF, **hourly shadow mask(s)** (geometry the network should not have to learn), sun altitude/azimuth.
   - Weather (Ta, RH, global radiation, wind, sun angles) injected through **FiLM** layers.
   - **Residual target:** predict Tmrt minus a simple physics prior (e.g. a sunlit/shaded two-state Tmrt estimate from the hour's weather and the shadow mask). Ablate each of the three ideas.
   - Keep it compact (it must train on a laptop GPU or Colab in < 1 h).

---

## 5. Evaluation protocol

- **Splits (save to `configs/splits.yaml`, reuse everywhere):** hold out whole tiles (spatial generalisation) and whole days (temporal). Target: 16–24 tiles (4–6 per neighbourhood type), with ≥ 1 test tile per type (~4–6 test tiles); 20–30 simulated days spread across Apr–Jun, with the 3 hottest held out as test days. The labels are cheap to generate, so the limit is diversity, not volume: each simulated day contributes only ~12 weather states, and with 3–5 days in total the FiLM weather branch would just learn the hour of day.
- **Never** split random pixels or random patches from the same tile/day into train and test.
- **Metrics:** MAE and RMSE in °C for Tmrt and UTCI; also by hour, by sunlit vs shaded pixels, and by neighbourhood type. R² secondary.
- **Intervention metric (key result):** for a held-out tile, error of predicted ΔTmrt / ΔUTCI (scenario − baseline) vs SOLWEIG's Δ, inside and around the new canopy.
- **Speed:** measure inference time vs SOLWEIG on the same hardware. SOLWEIG 0.1.x is fast (~8 s for one full day over 1 km² at 2 m on a 2-core cloud box), so do not claim the 22× speedup from Briegel et al.; report what you measure.
- Mask building pixels (no pedestrians on roofs) before computing any metric.
- Normalisation statistics from training data only. Fixed seeds. Log hyperparameters with each run.

---

## 6. Interventions

- **Street trees (main):** generate canopy variants (avenue rows along roads, park infill, random placements on open ground) with heights 6–12 m; never place canopy on building pixels. SOLWEIG gives ground truth; models predict the change.
- **Cool pavements (optional):** SOLWEIG `SurfaceData` accepts an albedo layer. Reflective ground can raise pedestrian Tmrt; report what happens either way.
- **Cool centres (phase 6, optional):** they reduce exposure, not outdoor heat. Model as access: share of population in the hottest cells within a 10-minute walk (OSM network) of a centre; greedy placement of new centres among candidate public buildings (schools, government buildings, metro stations) to maximise covered heat-exposed population.

---

## 7. Repository layout and conventions

```
physiheat/
├── AGENTS.md
├── README.md
├── requirements-demo.txt        # demo + data scripts (pinned solweig)
├── requirements.txt             # full stack once phases 3+ start (add lightgbm, torch, streamlit, plotly, geopandas, osmnx)
├── requirements-hpc.txt         # training-only stack for the Plaksha HPC (torch comes from the module, no solweig)
├── .gitignore
├── configs/                     # tiles.yaml, splits.yaml, model configs
├── demo/smoke_test.py
├── scripts/                     # 01_hitic_inspect.py ... numbered pipeline steps; cluster/ = Slurm jobs + sync
├── src/physiheat/
│   ├── data/                    # tile export, alignment, dataset/patch builders
│   ├── physics/                 # SOLWEIG runners, scenario generators, physics prior
│   ├── models/                  # lightgbm_baseline.py, schrodi_unet.py, physiheat_unet.py
│   ├── evaluation/              # metrics, plots, delta evaluation
│   └── exposure/                # cool-centre access analysis
├── app/app.py                   # Streamlit: reads saved outputs only
├── tests/
├── data/                        # raw/, processed/  (gitignored)
├── outputs/                     # solweig/, models/, figures/ (gitignored)
└── docs/                        # data_dictionary.md, hpc_runbook.md, report
```

Conventions:
- **CRS:** EPSG:32643 (WGS 84 / UTM 43N) for all tile rasters. **Pixel size:** 2 m. **Tile:** 1 km × 1 km (500 × 500 px) unless configured otherwise.
- **Heights:** metres above ground, float32. Building pixels = 0 canopy.
- **Time:** IST (UTC+5:30) everywhere after `scripts/03`. **Temperatures:** °C.
- **SOLWEIG outputs:** `outputs/solweig/<tile>/<scenario>/<YYYY-MM-DD>/{tmrt,shadow,utci}/<var>_<YYYYMMDD>_<HHMM>.tif` (the scripts currently omit `<scenario>`; add it when scenarios start).
- Tile list lives in `configs/tiles.yaml` (name, lat, lon, neighbourhood type). The team picks tiles; do not invent coordinates. Target types: urban village / dense low-rise, tree-lined planned colony, commercial core (e.g. near Connaught Place, ~28.632 N, 77.219 E: verify on a map), newer high-rise. Use the HiTIC May–June HI map to justify hotspot choice.
- Never commit data, rasters, NetCDF, checkpoints or credentials.
- Work module by module; each module gets a small test or a smoke check.

---

## 8. Known traps (verified while preparing this file)

1. **`cdsm_relative` must be `True` for canopy rasters that hold height above ground** (Meta canopy, our variants). With `False`, `SurfaceData.prepare()` runs without error but **trees cast no shade at all** (shadow = 1 under canopy). The smoke test asserts against this; add the same check (mean shadow under canopy < 0.5 at midday) to every SOLWEIG run script.
2. **Use `SurfaceData.prepare(...)`** (file paths + `working_dir`, or arrays + `pixel_size`). Building `SurfaceData(...)` directly and calling only `compute_svf()` skips preprocessing; in testing that also silently removed tree shade.
3. **ERA5 timestamps are UTC**, and `ssrd` is accumulated J/m² over the hour *ending* at `valid_time`. `scripts/03` converts to W/m² (÷ 3600) and stamps rows at UTC + 5:00 (the middle of the radiation hour in IST), so times land on whole IST hours. **SOLWEIG expects the END of the interval** and moves the sun back half a timestep itself, so pass `time_ist + 30 min` to `solweig.Weather`; passing `time_ist` puts the sun 30 minutes too early (found 24 Nov: 1.4–6.2 °C mean absolute Tmrt error per pixel depending on the hour, Connaught Place, 17 June). `src/physiheat/physics/weather.py` does this and `tests/test_dataset.py` guards it. New CDS files use `valid_time`, older ones `time`; the script handles both.
4. **`building_presence` is uncalibrated.** The 0.5 threshold in `scripts/02` is a starting guess: overlay one tile on imagery and adjust before exporting all tiles.
5. **Flat ground assumption** (DSM = building height, ground = 0). Fine for most of Delhi, not for the Ridge. Avoid Ridge tiles or add a DEM.
6. **SOLWEIG uses one air temperature, humidity and wind per tile.** Spatial variation in its UTCI comes from radiation/shade only; tree effects are shade only (no evapotranspirative air cooling). State this in the report.
7. **Midday sun in May/June is nearly overhead in Delhi**, so building shade is thin; trees dominate midday shade. Expect morning/evening hours to behave very differently: always report per-hour metrics.
8. HiTIC files are 2+ GB each: open lazily with xarray and crop Delhi (`scripts/01`); never load the whole file into memory.
9. **SOLWEIG's Tmrt appears capped at exactly 80 °C** (sample of 4 tiles x 3 days: 0.4 % of open pixels overall, 6–13 % at 15:00 on 28 May). Report test metrics with and without those pixels.

---

## 9. Phased task list (with acceptance criteria)

| Phase | Owner focus | Task | Done when |
|---|---|---|---|
| 0 | any | Installation demo (§0) | `SMOKE TEST PASSED` and pytest green |
| 1 | Neeti / Soham | Accounts: Earth Engine (project ID), CDS token + ERA5 licence; download HiTIC `HI` file | `scripts/01` prints dims/units; `*_delhi.nc` saved |
| 1 | Pragya | `configs/tiles.yaml` with 16–24 tiles (4–6 per neighbourhood type); export DSM/CDSM with `scripts/02`; confirm tile centres and building threshold on satellite imagery (`docs/prep/pragya_tiles_and_buildings.md`) | All tile pairs in `data/raw/tiles/`, same shape/CRS/transform (assert it); every tile `verified: true`; threshold recorded in `configs/preprocess.yaml` |
| 1 | Neeti | Canopy cut-off for the 1–2 m canopy "haze" (`docs/prep/neeti_canopy_cutoff.md`) | `canopy_min_height_m` recorded in `configs/preprocess.yaml` with reason |
| 1 | Soham | ERA5 for the hot season (Apr–Jun of a recent year) with `scripts/03`; pick 20–30 days spread across daily max Ta and daily radiation (include hazy/dusty low-radiation days); hold out the 3 hottest (`docs/prep/soham_simulation_days.md`) | CSV in `data/processed/` (incl. `wd`, `rain`), chosen days and held-out days listed in `configs/splits.yaml` |
| 2 | Pragya | Batch SOLWEIG: tiles × hours 07–18 × (baseline canopy on all chosen days + ~10 tree variants on a subset of ~5 days incl. test days); shade assertion in every run. Budget at ~8 s per tile-day: 24 tiles × 25 days ≈ 1.3 h baseline + 24 × 10 × 5 ≈ 2.7 h variants; measure on your machine first and ask before a > 30 min batch (§10) | Outputs on disk, run log with timings, sample figure per tile |
| 2 | Neeti | Dataset builder: aligned input stacks + labels, patching (e.g. 128–256 px) without crossing split boundaries; `configs/splits.yaml` | Dataloader smoke test passes; shapes and value ranges printed |
| 3 | Neeti | LightGBM baseline | Metrics JSON + predictions on test split |
| 3 | Neeti | Schrodi U-Net retrained on our data (adapt their code, keep architecture) | Same metrics on same split |
| 4 | Neeti | Physics-guided U-Net + ablations (shadow channels, FiLM, residual prior); one-batch overfit test first | Comparison table across all models |
| 5 | Pragya | Tree scenario on held-out tile: SOLWEIG Δ vs each model's Δ | Δ-error metrics + maps |
| 6 | (optional) | Cool-centre access analysis | Coverage map + numbers |
| 6 | Soham | Streamlit app: Overview, Heat map, Model comparison, Tree scenario, Data & limitations (+ cool centres) | `streamlit run app/app.py` works from saved outputs only |
| 7 | all | README, report sections, final review (leakage, CRS, units, masks, metrics) | Checklist below all ticked |

Final checklist: splits documented and reused; building pixels masked in metrics; normalisation fit on train only; all rasters checked for identical CRS/transform/shape; units in every figure; limitations section written (§8 items 5–7, HiTIC caveats, canopy/building data are model estimates, labels are SOLWEIG simulations not measurements, so models are emulators of SOLWEIG and inherit its errors); dashboard disclaimer present.

---

## 10. How to work with the humans

- Ask before: downloading anything > 1 GB, starting runs expected to take > 30 min, or changing the research framing in §1.
- Never guess dataset variable names, units or band names: print them from the actual files and record them in `docs/data_dictionary.md`.
- Prefer small PR-sized changes on branches (`feature/data-tiles`, `feature/solweig-batch`, `feature/lightgbm`, `feature/schrodi-baseline`, `feature/physiheat-unet`, `feature/scenarios`, `feature/dashboard`).
- When something fails, report the exact error and what you tried; do not silently switch approaches.
- **Training runs on the Plaksha HPC, never on the laptop** (see `docs/hpc_runbook.md`): labels live in `/scratch/$USER/physiheat`, code and run artefacts in `/home`. `scripts/cluster/sync_to_hpc.sh` streams the repo (`git archive HEAD`) and the labels; Slurm jobs are `scripts/cluster/job_train.sh` and `job_lightgbm.sh`.

---

## Appendix A: files for the installation demo and data pipeline (tested)

These were run on 22 Nov 2026 in a fresh Python 3.13 environment: the smoke test and unit test pass; `scripts/03` and `scripts/04` were tested end to end on fake data shaped like real ERA5 files and real tiles. `scripts/01` and `scripts/02` are syntax-checked only (they need the real HiTIC file and Earth Engine credentials). Updated 22 Nov 2026: `scripts/03` now downloads Apr–Jun, adds `wd` and `rain`, and can read a zipped CDS download; the unit test covers the new columns. The real CDS download, `scripts/01` on the real HiTIC file and `scripts/02` with Earth Engine were all run successfully on 22 Nov 2026.

### `requirements-demo.txt`

```text
solweig==0.1.0b104
numpy
pandas
xarray
netCDF4
rasterio
matplotlib
pytest
pyyaml
```

### `.gitignore`

```text
.venv/
__pycache__/
.ipynb_checkpoints/
.pytest_cache/
data/
outputs/
*.nc
*.tif
*.tiff
*.pt
.env
.cdsapirc
```

### `demo/smoke_test.py`

```python
"""PhysiHeat installation demo. Needs no accounts and no downloads.

Builds a synthetic 500 m x 500 m Delhi-style tile (2 m pixels) as georeferenced
GeoTIFFs, runs SOLWEIG for a hot afternoon with and without extra street trees,
checks that trees really cast shade, and saves a preview figure.

Run from the repo root:  python demo/smoke_test.py
"""
import datetime as dt
import logging
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
import solweig

logging.disable(logging.INFO)
ROOT = Path("outputs/demo")
TILES = ROOT / "tiles"
TILES.mkdir(parents=True, exist_ok=True)

N, PX = 250, 2.0                                   # 250 px x 2 m = 500 m
TRANSFORM = from_origin(714000, 3168000, PX, PX)    # somewhere in central Delhi, UTM 43N
CRS = "EPSG:32643"


def write_tif(path, arr):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype="float32", crs=CRS, transform=TRANSFORM, nodata=None) as dst:
        dst.write(arr.astype("float32"), 1)


def read_tif(path):
    with rasterio.open(path) as src:
        return src.read(1)


# ---- 1. synthetic surface: dense low-rise blocks, a N-S arterial road, a small park
rng = np.random.default_rng(3)
dsm = np.zeros((N, N), np.float32)
for r in range(0, N, 22):
    for c in range(0, N, 22):
        if 85 < c < 140 or (r > 170 and c > 160):
            continue                                  # leave room for road and park
        dsm[r + 2:r + 20, c + 2:c + 20] = rng.choice([6, 9, 12, 15], p=[.3, .35, .25, .1])
yy, xx = np.mgrid[0:N, 0:N]
cdsm = np.zeros_like(dsm)
for _ in range(60):                                   # park trees
    r, c = rng.integers(175, N - 3), rng.integers(165, N - 3)
    cdsm[(yy - r) ** 2 + (xx - c) ** 2 < rng.integers(4, 10)] = rng.uniform(6, 12)
cdsm_trees = cdsm.copy()                              # scenario: add avenue trees on both road edges
for r in range(5, N, 8):
    for c in (112, 132):
        cdsm_trees[(yy - r) ** 2 + (xx - c) ** 2 < 9] = 9.0
cdsm[dsm > 0] = 0
cdsm_trees[dsm > 0] = 0
road = np.zeros((N, N), bool)
road[:, 108:137] = True

write_tif(TILES / "demo_dsm.tif", dsm)
write_tif(TILES / "demo_cdsm.tif", cdsm)
write_tif(TILES / "demo_cdsm_trees.tif", cdsm_trees)

# ---- 2. one hot afternoon (illustrative numbers, not observations)
location = solweig.Location(latitude=28.61, longitude=77.21, utc_offset=5.5)
weather = [solweig.Weather(datetime=dt.datetime(2024, 5, 28, h), ta=ta, rh=rh, global_rad=g, ws=2.5)
           for h, ta, rh, g in [(12, 44, 16, 930), (13, 45, 15, 900), (14, 45, 15, 860), (15, 44, 15, 760)]]

# ---- 3. run baseline and scenario through the documented GeoTIFF path
results = {}
for name, cd in [("baseline", "demo_cdsm.tif"), ("trees", "demo_cdsm_trees.tif")]:
    t0 = time.time()
    surface = solweig.SurfaceData.prepare(
        dsm=str(TILES / "demo_dsm.tif"), cdsm=str(TILES / cd),
        working_dir=str(ROOT / "cache" / name),
        dsm_relative=False, cdsm_relative=True, force_recompute=True)  # canopy = height above ground
    out = ROOT / "solweig" / name
    solweig.calculate(surface, weather=weather, location=location,
                      output_dir=str(out), outputs=["tmrt", "shadow", "utci"])
    results[name] = {v: read_tif(out / v / f"{v}_20240528_1400.tif") for v in ("tmrt", "shadow", "utci")}
    with rasterio.open(out / "tmrt" / "tmrt_20240528_1400.tif") as src:
        assert src.crs.to_string() == CRS, "output lost its georeference"
    print(f"{name:9s} SOLWEIG run: {time.time() - t0:.1f} s")

# ---- 4. checks
b, t = results["baseline"], results["trees"]
new_canopy = (cdsm_trees > 0) & (cdsm == 0)
shade_under_new_trees = float(t["shadow"][new_canopy].mean())
assert shade_under_new_trees < 0.5, (
    f"Trees cast no shade (mean shadow {shade_under_new_trees:.2f}; 1 = sunlit). "
    "Surface was probably built without preprocessing; use SurfaceData.prepare().")
open_ground = dsm == 0
print(f"Tmrt 2 pm, open sun vs shade: {b['tmrt'][open_ground & (b['shadow'] > .9)].mean():.1f} vs "
      f"{b['tmrt'][open_ground & (b['shadow'] < .1)].mean():.1f} °C")
d_tmrt = (t["tmrt"] - b["tmrt"])[road].mean()
d_utci = (t["utci"] - b["utci"])[road].mean()
print(f"Avenue-tree scenario, road mean change at 2 pm: Tmrt {d_tmrt:+.1f} °C, UTCI {d_utci:+.1f} °C")

# ---- 5. preview figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ext = [0, N * PX, 0, N * PX]
panels = [
    (np.where(dsm > 0, dsm, np.nan), "Input: building heights (DSM)", "viridis", "m"),
    (np.where(cdsm_trees > 0, cdsm_trees, np.nan), "Input: canopy heights, scenario (CDSM)", "Greens", "m"),
    (np.where(dsm > 0, np.nan, b["tmrt"]), "Tmrt 2 pm, baseline", "inferno", "°C"),
    (np.where(dsm > 0, np.nan, t["tmrt"]), "Tmrt 2 pm, + avenue trees", "inferno", "°C"),
    (np.where(dsm > 0, np.nan, t["tmrt"] - b["tmrt"]), "Change in Tmrt (scenario - baseline)", "RdBu_r", "°C"),
]
fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), constrained_layout=True)
vmin, vmax = np.nanmin(panels[2][0]), np.nanmax(panels[2][0])
for i, (ax, (img, title, cmap, unit)) in enumerate(zip(axes, panels)):
    kw = {"vmin": vmin, "vmax": vmax} if i in (2, 3) else {}
    if i == 4:
        lim = np.nanmax(np.abs(img)); kw = {"vmin": -lim, "vmax": lim}
    im = ax.imshow(img, cmap=cmap, extent=ext, **kw)
    ax.set_title(title, fontsize=11); ax.set_xlabel("m")
    fig.colorbar(im, ax=ax, shrink=.8, label=unit)
fig.suptitle("PhysiHeat smoke test: synthetic Delhi-style tile, 28 May, 2 pm IST (illustrative weather)")
fig.savefig(ROOT / "smoke_test_preview.png", dpi=110)
print(f"Preview saved to {ROOT / 'smoke_test_preview.png'}")
print("SMOKE TEST PASSED")
```

### `scripts/01_hitic_inspect.py`

```python
"""Inspect one HiTIC-India monthly file and cut out Delhi.
Usage: python 01_hitic_inspect.py data/raw/hitic_india/HI_monthly_mean_2003_2020.nc
"""
import sys, xarray as xr

path = sys.argv[1]
ds = xr.open_dataset(path)          # lazy: reads only the header, not 2 GB
print(ds)                           # dims, coords, variables, attributes
for v in ds.data_vars:
    print(v, ds[v].dims, ds[v].attrs)  # look for 'units' and 'long_name'

# find coordinate names whatever the file calls them
lat = next(c for c in ds.coords if c.lower().startswith("lat") or c == "y")
lon = next(c for c in ds.coords if c.lower().startswith("lon") or c == "x")
print("lat range", float(ds[lat].min()), float(ds[lat].max()),
      "| lon range", float(ds[lon].min()), float(ds[lon].max()))

# Delhi NCT bounding box (WGS84)
S, N, W, E = 28.40, 28.90, 76.83, 77.35
lat_slice = slice(N, S) if ds[lat][0] > ds[lat][-1] else slice(S, N)  # handle descending lat
delhi = ds.sel({lat: lat_slice, lon: slice(W, E)})
print(delhi)
delhi.to_netcdf(path.replace(".nc", "_delhi.nc"))   # a few MB, safe to share
```

### `scripts/02_gee_export_tile.py`

```python
"""Export aligned building-height and canopy-height rasters for one tile.
One-time setup: pip install earthengine-api requests
  Sign-in, either:
  - service account (preferred; `earthengine authenticate` was blocked by Google for us):
    put its JSON key at ~/.config/physiheat/ee-key.json, or point EE_KEY_FILE at it.
    Keep the key OUTSIDE the repo and never commit or share it.
  - or personal login: earthengine authenticate
Usage: python 02_gee_export_tile.py <tile_name> <lat> <lon>
"""
import json, os, sys
from pathlib import Path
import ee, requests

PROJECT = "physiheat"                 # the Cloud project registered for Earth Engine


def init_ee():
    key = Path(os.environ.get("EE_KEY_FILE", Path.home() / ".config" / "physiheat" / "ee-key.json"))
    if key.is_file():
        email = json.loads(key.read_text())["client_email"]
        ee.Initialize(ee.ServiceAccountCredentials(email, str(key)), project=PROJECT)
    else:
        ee.Initialize(project=PROJECT)


name, lat, lon = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
init_ee()

CRS, SCALE, HALF = "EPSG:32643", 2, 500          # UTM 43N, 2 m pixels, 1 km x 1 km tile
NPX = 2 * HALF // SCALE                          # 500 x 500 px, identical for every tile
# Snap the tile to a 2 m UTM grid so every export has the same shape and aligned pixels
# (exporting by `region` gave 499 x 498 px).
from rasterio.warp import transform as reproject_pts
(cx,), (cy,) = reproject_pts("EPSG:4326", CRS, [lon], [lat])
x0, y0 = round((cx - HALF) / SCALE) * SCALE, round((cy + HALF) / SCALE) * SCALE   # upper-left corner
GRID = {"crs": CRS, "crs_transform": [SCALE, 0, x0, 0, -SCALE, y0], "dimensions": f"{NPX}x{NPX}",
        "format": "GEO_TIFF"}
region = ee.Geometry.Rectangle([x0, y0 - 2 * HALF, x0 + 2 * HALF, y0], ee.Projection(CRS), False)

# Buildings: Open Buildings 2.5D Temporal, 2023 layer
ob = (ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
      .filterBounds(region)
      .filter(ee.Filter.calendarRange(2023, 2023, "year"))
      .mosaic())
import yaml                                        # uncalibrated confidence: threshold decided in docs/prep
PRESENCE_TH = yaml.safe_load(open("configs/preprocess.yaml"))["building_presence_threshold"]
is_bldg = ob.select("building_presence").gt(PRESENCE_TH)
bldg_h = ob.select("building_height").updateMask(is_bldg).unmask(0).rename("bldg_h")

# Trees: Meta/WRI 1 m canopy height (v1)
chm = (ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
       .filterBounds(region).mosaic().select([0]).rename("canopy_h"))
chm = chm.where(is_bldg, 0).unmask(0)               # no trees on rooftops

for img, tag in [(bldg_h, "dsm"), (chm, "cdsm")]:
    url = img.toFloat().getDownloadURL(GRID)
    r = requests.get(url, timeout=300); r.raise_for_status()
    out = f"data/raw/tiles/{name}_{tag}.tif"
    open(out, "wb").write(r.content)
    import rasterio
    with rasterio.open(out, "r+") as dst:      # EE writes nodata=-inf although there are no gaps
        dst.nodata = None
        assert dst.shape == (NPX, NPX) and dst.crs.to_string() == CRS, (dst.shape, dst.crs)
    print("saved", out)
```

### `scripts/03_era5_weather.py`

```python
"""Download hourly ERA5 for Delhi and convert to SOLWEIG weather (IST).
One-time setup: pip install cdsapi xarray netCDF4 pandas
  then put your CDS token in ~/.cdsapirc:
    url: https://cds.climate.copernicus.eu/api
    key: <YOUR-PERSONAL-ACCESS-TOKEN>
  and accept the ERA5 licence once on the dataset web page.
"""
import zipfile
import numpy as np, pandas as pd, xarray as xr

YEAR, MONTHS = 2024, (4, 5, 6)                   # hot season: April-June
CSV = f"data/processed/era5_delhi_{YEAR}_amj.csv"

def download(year=YEAR, month=5, out=None):
    import cdsapi
    out = out or f"data/raw/era5_delhi_{year}_{month:02d}.nc"
    cdsapi.Client().retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"],
        "variable": ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind",
                     "10m_v_component_of_wind", "surface_solar_radiation_downwards", "surface_pressure",
                     "total_precipitation"],      # 'rain' input of the Schrodi baseline
        "year": [str(year)], "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [28.75, 77.0, 28.50, 77.375],    # N, W, S, E around central Delhi
        "data_format": "netcdf", "download_format": "unarchived",
    }, out)
    return out

def open_era5(path):
    """New CDS may return a zip of per-stepType NetCDFs (instant vs accumulated) when
    variables of both kinds are requested, even with 'unarchived'. Merge them if so."""
    if zipfile.is_zipfile(path):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".nc")]
            z.extractall(tmp, members=names)                 # netCDF4 needs real file paths
            parts = []
            for n in names:
                with xr.open_dataset(f"{tmp}/{n}") as d:
                    parts.append(d.load())
            return xr.merge(parts, compat="override")
    return xr.open_dataset(path)

def to_table(path, lat=28.61, lon=77.21):
    ds = open_era5(path)
    tname = "valid_time" if "valid_time" in ds.coords else "time"
    p = ds.sel(latitude=lat, longitude=lon, method="nearest")
    t = p["t2m"].values - 273.15
    td = p["d2m"].values - 273.15
    rh = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))
    df = pd.DataFrame({
        # ERA5 is UTC. IST = UTC+5:30, and ssrd is the total for the hour ENDING at valid_time,
        # so stamp each row at the middle of that hour: UTC + 5:30 - 0:30 = UTC + 5:00 (whole IST hours)
        "time_ist": pd.to_datetime(p[tname].values) + pd.Timedelta(hours=5),
        "ta": t, "rh": np.clip(rh, 0, 100),
        "ws": np.hypot(p["u10"].values, p["v10"].values),
        # meteorological convention: direction the wind blows FROM, degrees clockwise from north
        "wd": np.degrees(np.arctan2(-p["u10"].values, -p["v10"].values)) % 360,
        "global_rad": np.clip(p["ssrd"].values / 3600.0, 0, None),  # J/m2 per hour -> mean W/m2 over that hour
        "rain": np.clip(p["tp"].values * 1000.0, 0, None),           # m over the hour ending valid_time -> mm/h
        "pressure": p["sp"].values / 100.0,                          # Pa -> hPa
    })
    return df

if __name__ == "__main__":
    df = pd.concat([to_table(download(YEAR, m)) for m in MONTHS], ignore_index=True)
    # the UTC->IST shift leaves partial days at the edges (e.g. 1 July 00-04 IST): keep whole days only
    df = df[df.groupby(df.time_ist.dt.date).time_ist.transform("size") == 24]
    df.to_csv(CSV, index=False)
    daily = df.set_index("time_ist").resample("D").agg({"ta": "max", "global_rad": "sum", "rain": "sum"})
    daily.columns = ["ta_max_C", "rad_Wh_m2", "rain_mm"]
    print("hottest days:\n", daily.sort_values("ta_max_C", ascending=False).head(10))
    print("dullest days (hazy/cloudy, useful for weather variety):\n", daily.sort_values("rad_Wh_m2").head(10))
    print("pick ~20-30 days spread across ta_max and rad_Wh_m2; keep the hottest 3 as held-out test days")
```

### `scripts/04_run_solweig_tile.py`

```python
"""Run SOLWEIG for one tile and one day, using the ERA5 table. For the batch use scripts/05_run_solweig.py, which
uses the AGENTS.md folder layout and checks that trees cast shade.
Usage: python 04_run_solweig_tile.py <tile_name> <YYYY-MM-DD>
"""
import sys, pandas as pd, solweig

name, day = sys.argv[1], sys.argv[2]
surface = solweig.SurfaceData.prepare(
    dsm=f"data/raw/tiles/{name}_dsm.tif",
    cdsm=f"data/raw/tiles/{name}_cdsm.tif",
    working_dir=f"data/processed/solweig_cache/{name}",
    dsm_relative=False,          # flat-ground assumption: DSM = building height, ground = 0 m
    cdsm_relative=True,          # canopy rasters are height above ground; False silently disables tree shade
)
df = pd.read_csv("data/processed/era5_delhi_2024_amj.csv", parse_dates=["time_ist"])
df = df[(df.time_ist.dt.strftime("%Y-%m-%d") == day) & df.time_ist.dt.hour.between(7, 18)]
# time_ist is the MIDDLE of the hour, but solweig.Weather wants its END and moves the sun back half a step itself.
# Without the + 30 min the sun is half an hour too early. Output files are therefore named HH30.
HALF = pd.Timedelta(minutes=30)
weather = [solweig.Weather(datetime=(r.time_ist + HALF).to_pydatetime(), ta=r.ta, rh=r.rh,
                           global_rad=r.global_rad, ws=r.ws, pressure=r.pressure)
           for r in df.itertuples()]
location = solweig.Location(latitude=28.61, longitude=77.21, utc_offset=5.5)
solweig.calculate(surface, weather=weather, location=location,
                  output_dir=f"outputs/solweig/{name}/{day}",
                  outputs=["tmrt", "shadow", "utci"])
```

### `tests/test_era5_weather.py`

```python
"""Checks the ERA5 -> SOLWEIG weather conversion on a tiny fake file shaped like a new-CDS download."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("era5", Path(__file__).parents[1] / "scripts" / "03_era5_weather.py")
era5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(era5)


def make_fake(path):
    t = pd.date_range("2024-05-28 00:00", periods=24, freq="h")        # UTC, new-CDS 'valid_time'
    lat, lon = np.array([28.75, 28.5]), np.array([77.0, 77.25])
    def grid(v):
        return (("valid_time", "latitude", "longitude"), np.broadcast_to(np.asarray(v, float)[:, None, None], (24, 2, 2)).copy())
    ssrd = np.zeros(24); ssrd[8] = 900 * 3600                           # 900 W/m2 during the hour ending 08:00 UTC
    xr.Dataset({"t2m": grid(np.full(24, 313.15)), "d2m": grid(np.full(24, 283.15)),
                "u10": grid(np.full(24, 3.0)), "v10": grid(np.full(24, 4.0)),
                "ssrd": grid(ssrd), "sp": grid(np.full(24, 97500.0)),
                "tp": grid(np.full(24, 0.002))},                                 # 2 mm in each hour
               coords={"valid_time": t, "latitude": lat, "longitude": lon}).to_netcdf(path)


def test_to_table(tmp_path):
    f = tmp_path / "fake.nc"
    make_fake(f)
    df = era5.to_table(f)
    assert len(df) == 24
    assert (df.time_ist.dt.minute == 0).all()                           # whole IST hours
    row = df[df.global_rad > 0].iloc[0]
    assert row.time_ist == pd.Timestamp("2024-05-28 13:00")             # 08:00 UTC -> 13:00 IST (mid-hour stamp)
    assert abs(row.global_rad - 900) < 1e-6                              # J/m2 per hour -> W/m2
    assert abs(df.ta.iloc[0] - 40.0) < 1e-6                              # K -> degC
    assert abs(df.ws.iloc[0] - 5.0) < 1e-6                               # hypot(3, 4)
    assert abs(df.wd.iloc[0] - 216.87) < 0.01                            # wind toward NE comes FROM the SW
    assert abs(df.rain.iloc[0] - 2.0) < 1e-6                             # m -> mm
    assert abs(df.pressure.iloc[0] - 975.0) < 1e-6                       # Pa -> hPa
    assert 15 < df.rh.iloc[0] < 30                                        # 40 C air, 10 C dewpoint ~ 16-17 %
```

Typical real-data run once credentials exist:

```bash
python scripts/01_hitic_inspect.py data/raw/hitic_india/HI_monthly_mean_2003_2020.nc
python scripts/02_gee_export_tile.py cp 28.632 77.219      # one tile; repeat per tile in configs/tiles.yaml
python scripts/03_era5_weather.py                          # edit YEAR / MONTHS at the top first (3 CDS requests)
python scripts/04_run_solweig_tile.py cp 2024-05-28        # use a hot day printed by script 03
```

Folders the scripts expect: `mkdir -p data/raw/hitic_india data/raw/tiles data/processed outputs`.
Extra packages for scripts 01–03: `pip install earthengine-api requests cdsapi` then `earthengine authenticate`.
