# Stage 1: reproduce and beat the baseline on the baseline's own dataset (Freiburg)

Written 2 Dec 2026. Stage 2 (Delhi transfer + tree scenarios) is the existing AGENTS.md pipeline.

## Mind map

```mermaid
mindmap
  root((Stage 1<br/>Freiburg, 1 m, Tmrt))
    Dataset: Briegel 2024 HTC-NN, Zenodo 7974307
      173 areas, 500 x 500 px
      DSM.GB absolute, DSM.V trees relative, LCC, walls, 15 SVFs
      hourly forcing 2019-2022, UTC, Kdown = hour ending at stamp
      missing: Tmrt labels, DEM 172 of 173, sensors
      split: Schrodi 5 test areas, 35 of 56 train areas, 5 extra val areas
    Baseline C0: Schrodi 2023 ConvEncoderDecoder
      16 channels DEM DSM veg LCC WA WH 10 SVFs
      9 raw weather values added at the bottleneck
      L1, Adam 1e-3, ExpLR 0.9999, 256 px crops, batch 32
      paper: 1.93 K L1 vs SOLWEIG
    Our ladder C1 to C4
      C1 attention gates + CBAM + CoordConv
      C2 + multi-scale FiLM weather
      C3 + transformer bottleneck
      C4 + shadow input + residual physics prior + edge and tail loss
    SOLWEIG labels, regenerated
      dsm absolute, dem estimated, cdsm relative, land cover UMEP codes
      12 daylight hours 06-17 UTC, 28 days
      tree-shade guard every day
      solweig 0.1.0b104, not the authors' version
```

## What the archive does and does not contain (checked 1-2 Dec 2026)

| Item | In `HTC-NN_data`? | What we do |
|---|---|---|
| Spatial inputs per area (`r.DSM.GB`, `r.DSM.V`, `r.LCC`, `r.WA`, `r.WH`, `svfs/*.tif`) | yes, 173 areas, EPSG:25832, 1 m | use as is |
| Hourly forcing (`forcing_data/Forcing_UNet/*.csv`) | yes, 2019-2022 | use as is (timing below) |
| DEM (`r.DEM.tif`) | 1 of 173 areas (city releases it on request) | estimated: building pixels take the nearest ground elevation, light blur. On the one real DEM: MAE 0.07 m, mean building height 6.94 vs 6.93 m |
| SOLWEIG Tmrt training labels | **no** | regenerated with SOLWEIG (`solweig 0.1.0b104`) |
| U-Net training script | no (HTC-NN has prediction only; pretrained `model_10.pt` is in the code zip) | Schrodi et al.'s `train_tmrt.py` setup, ported |
| Street-sensor data | no (on request) | not needed for an emulator benchmark |

Forcing timing (verified, `tests/test_freiburg.py`): `dt` is **UTC** (ElevationAngle matches the sun at `dt` as
UTC to 0.06 deg); `Kdown` is the mean over the hour **ending** at `dt`. So SOLWEIG runs in UTC with the stamp as the
interval end (no +30 min shift, unlike Delhi). Pressure is kPa in the archive, converted to hPa for SOLWEIG.

## The split (`configs/splits_freiburg.yaml`, made by `scripts/10_freiburg_prepare.py --select`)

- **Test areas:** Schrodi et al.'s 5 (`utilities.TEST_AREAS`): new/medium/old residential, industrial, dense centre.
- **Train areas:** the 35 of Schrodi's 56 `TRAIN_AREAS` that are in the public archive (21 are not; listed in the yaml).
- **Val areas:** 5 other archive areas with at least 5 % buildings (seed 2026). Schrodi et al. had no separate
  validation set (they printed test error each epoch); we keep test untouched until the end.
- **Days:** May-Sep 2019-2022. Test = the 3 hottest non-adjacent days (2019-07-24, 2020-07-31, 2022-08-04; +/-1 day
  excluded), train 22 / val 3 by farthest-point sampling on daily max Ta and daytime radiation. Hours 06-17 UTC.
- Cells as in Delhi: `test` (unseen areas x unseen days) is the headline; `test_space`, `test_time` also scored.

## Step-by-step (the doc's checklist, corrected for what is actually possible)

| # | Checklist item (from the research doc) | What we actually do | Status |
|---|---|---|---|
| 1 | Confirm scope: Briegel 2024 as baseline, beat it on Freiburg, then Delhi transfer | Baseline = **Schrodi et al. 2023 U-Net** (same Freiburg data family; its 1.93 K L1 is an emulator-vs-SOLWEIG number we can measure; HTC-NN's 6.18 K is vs street sensors, which are not public). State the regenerated-label deviation to the instructor. | **you** |
| 2 | Download and audit the Zenodo archives; optionally email the authors | Archive audited (table above). Email draft: `docs/email_freiburg_authors.md` (asks for Tmrt outputs, DEM, SOLWEIG settings). | done / **you send** |
| 3 | Leakage-free spatial + temporal splits incl. heatwaves | `configs/splits_freiburg.yaml`: whole areas and whole days, heatwave test days, buffer days. `dataset.assert_no_leak` + normalisation fitted on train only. | done |
| 4 | Lock in Config 0 before iterating; log RMSE, MAE, MBE, R², heat-tail RMSE, runtime | `--config C0`. Every run's `metrics_*.json` has MAE, RMSE, bias (MBE), R² overall, by hour, sunlit/shaded, Tmrt >= 60 °C tail (UTCI >= 32 / >= 38 for UTCI), without the 80 °C cap, Schrodi's 256 px protocol, and ms per tile. | code done; C0 to run on HPC |
| 5 | Configs 1-4 one change at a time, 3 seeds, mean ± sd | `configs/model_ladder.yaml` C1-C4 (below). Seeds 0, 1, 2. **Not trained yet** (team decision). | code done |
| 6 | Delhi transfer: zero-shot and fine-tuned, error maps | Use our existing Delhi SOLWEIG pipeline (not SOLWEIG-GPU/GLIDE-SOL: ours already works and guards the known traps). Delhi has no land-cover map and no DEM, so transfer runs use `--no-landcover` (flat ground = DEM 0). | Stage 2 |

## The ladder (`configs/model_ladder.yaml`)

| Config | Adds | Why (literature) |
|---|---|---|
| C0 | Schrodi ConvEncoderDecoder, their inputs/optimiser, raw weather at the bottleneck | the baseline |
| C1 | Attention gates on skips + CBAM on every block + CoordConv; weather still at the bottleneck | sharper weighting around facades/canopies (Oktay 2018, Woo 2018, Patil 2025) |
| C2 | Multi-scale FiLM: weather scales/shifts features at all 7 levels | sun angle x geometry interaction at every resolution (GSM-UTCI) |
| C3 | 2 transformer layers at the 1/8 bottleneck (any tile size; sine/cosine positions) | long low-sun shadows 80-150 m away (ViT/TransUNet) |
| C4 | Hourly shadow channel + residual on a sunlit/shaded Tmrt prior + Huber, shadow-edge gradient and heat-tail loss | physics guidance (ours); edge-preserving and tail losses |

Our models also get one-hot land-cover channels (paved, grass, bare soil, water) in Freiburg, because the SOLWEIG
labels use land cover there and C0 sees it too (`--no-landcover` ablates it).

Ablations of C4: `--no-shadow`, `--no-residual`, `--loss l1`, `--transformer 0`, `--no-film`.

## Where things live (laptop)

| What | Where | Size |
|---|---|---|
| Code, splits, forcing CSV, this guide | the repo | small |
| Prepared inputs (`dsm/dem/cdsm/lcc.tif`, `static_inputs.npz`) | `~/physiheat-data/raw/freiburg/<area>/` | ~0.3 GB |
| SOLWEIG labels | `~/physiheat-data/outputs/solweig_freiburg/<area>/baseline/<day>/{tmrt,shadow,utci}/` | ~9 GB |
| SOLWEIG cache, logs, local model runs | `~/physiheat-data/{cache,logs,models}/` | small |
| Python env | `~/.venvs/physiheat` | |

The repo sits on the iCloud-synced Desktop with "Optimize Mac Storage": macOS had evicted 16k files of the repo's
`.venv` (imports hung for minutes) and 89 repo files including git packs (the "corrupt pack" error). Bulk data and
the environment are therefore kept outside it (`PHYSIHEAT_DATA` overrides the data root). Moving the repo itself
off the Desktop (e.g. `~/code/physiheat`) is recommended.

Tmrt/UTCI labels keep 10 of 23 float32 mantissa bits (`solweig_runner.groom`): max error 0.03 °C, files ~45 %
smaller, so the full set fits the laptop's free disk.

## Commands

```bash
# 0. local environment OUTSIDE iCloud (the Desktop is iCloud-synced; .venv files were evicted and imports hung)
python3.11 -m venv ~/.venvs/physiheat
~/.venvs/physiheat/bin/pip install solweig==0.1.0b104 numpy pandas rasterio scipy pyyaml pytest matplotlib torch lightgbm xarray netCDF4
export PHYSIHEAT_DOMAIN=freiburg HTCNN_ARCHIVE=~/Downloads/HTC-NN_data
PY=~/.venvs/physiheat/bin/python

# 1. inputs, split, forcing (1 min)
$PY scripts/10_freiburg_prepare.py            # add --select only to re-draw the split

# 2. SOLWEIG labels (Apple GPU: ~7 s per area + ~2.3 s per area-day; 1015 area-days ~ 45 min)
$PY scripts/11_freiburg_labels.py --cells train val test test_space test_time

# 3. checks
$PY -m pytest -q tests
$PY scripts/06_check_dataset.py --root ~/physiheat-data/outputs/solweig_freiburg --weather data/processed/freiburg_forcing.csv

# 4. Config 0: run on the HPC (step 6). On the Mac (Apple GPU) one epoch took >10 min, so 10 epochs ~2-3 h.
#    Local alternative, only if needed:
$PY scripts/09_train_unet.py --config C0 --epochs 10 --num-workers 4 --outdir ~/physiheat-data/models/C0_s0
$PY scripts/08_train_lightgbm.py --root ~/physiheat-data/outputs/solweig_freiburg --weather data/processed/freiburg_forcing.csv --outdir ~/physiheat-data/models/lightgbm

# 5. wiring check for C1-C4 without training (one forward/backward, no weight update)
for C in C1 C2 C3 C4; do $PY scripts/09_train_unet.py --config $C --limit 8 --batch-size 4 --patch 256 --dry-run --outdir /tmp/dry_$C; done

# 6. HPC: see "HPC job list" below (nothing is submitted automatically)
```

## HPC job list

Setup (once): commit (the sync sends `git archive HEAD`), then from the repo root on the campus network
`DOMAIN=freiburg bash scripts/cluster/sync_to_hpc.sh <hpc-user>` (code + forcing CSV + 8.7 GB labels to
`/scratch/<user>/physiheat/outputs/solweig_freiburg`, sizes verified), then on the cluster, in `~/physiheat`:
`source scripts/cluster/env.sh && PHYSIHEAT_DOMAIN=freiburg python scripts/06_check_dataset.py --root
/scratch/$USER/physiheat/outputs/solweig_freiburg --weather data/processed/freiburg_forcing.csv` must print
`DATASET CHECK PASSED`.

| # | Job | Command (from `~/physiheat`) | GPU |
|---|---|---|---|
| 0 | smoke: one forward/backward of the biggest config | `sbatch scripts/cluster/job_train_freiburg.sh C4 0 --dry-run --limit 8` | minutes |
| 1-3 | C0 baseline, seeds 0, 1, 2 (10 epochs, batch 32) | `sbatch scripts/cluster/job_train_freiburg.sh C0 0` (then `1`, `2`) | yes |
| 4 | LightGBM (CPU) | `sbatch scripts/cluster/job_lightgbm_freiburg.sh` | no |
| 5-16 | C1, C2, C3, C4 x seeds 0, 1, 2 (20 epochs, batch 16) | `sbatch scripts/cluster/job_train_freiburg.sh C1 0` ... `C4 2` | yes |
| 17-20 | C4 ablations, seed 0 | `... C4 0 --no-shadow`, `--no-residual`, `--loss l1`, `--no-landcover` | yes |
| opt. | UTCI target | `... C0 0 --target utci`, `... C4 0 --target utci` | yes |

Course QOS: at most 2 jobs queued, 4 h per job, 30 GPU-h per month. Submit the smoke test with C0 seed 0, read
the epoch time from `physiheat-fr-<jobid>.out`, then plan the rest (20 jobs are close to the monthly budget).
A job that hits the 4 h wall: `RUN=~/physiheat-runs/<that-run> sbatch scripts/cluster/job_train_freiburg.sh <C> <seed> --resume`
continues from `last.pt` (weights, optimiser, LR schedule, epoch). Results: `~/physiheat-runs/<run>/metrics_*.json`.

## Deviations to state in the report

1. Labels regenerated with `solweig 0.1.0b104` (Rust/GPU rewrite of UMEP SOLWEIG), not the authors' SOLWEIG; the
   absolute numbers are therefore close to, not identical with, Schrodi et al.'s setting.
2. DEM estimated for 172 of 173 areas (validated: 0.07 m MAE under buildings on the one real DEM).
3. 35 of Schrodi's 56 training areas (21 are not in the public archive); separate 5-area validation set.
4. Our 28 days (May-Sep 2019-2022), 12 daylight hours; Schrodi et al.'s days/hours are not stated in their code.
   Daylight-only metrics are harder than all-hours metrics (night Tmrt is easy), so compare like with like:
   report our C0 next to our C1-C4, and the paper's 1.93 K only as context.
5. Schrodi's test L1 is computed on 500 px tiles resized to 256 px; we report that protocol
   (`schrodi_protocol_256px`) and full-resolution metrics.
6. Config 0 settings follow their README (`train_tmrt.py --skip 1 2 3 --amp --clip_grad --without_aveg`, defaults
   dimension 64, 10 epochs, batch 32, 256 px crops). Their command has no `--apply_mask`, so their training loss
   includes roof pixels; ours masks buildings (AGENTS.md section 5) for every config. We train in fp32 (no AMP).
7. The weather vector carries the archive's sun angles at the END of each hour, while SOLWEIG shades at mid-hour
   (~30 min apart). Identical for every config, so it does not bias the comparison.
8. `--model schrodi` now means the faithful port in both domains; Delhi results made earlier with the simplified
   network are `--model schrodi_simple`.
9. Labels stored with 10-bit mantissa (max 0.03 °C error).
