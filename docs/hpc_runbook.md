# Running PhysiHeat on the Plaksha HPC

Cluster: `plakshahpc`, login `ssh <user>@10.1.45.201`. Roughly 300 people share it: no compute on the login node,
ask only for the resources you need, and treat `/scratch` as temporary. The examples below use the account
`neeti.kurulkar.pg26`; substitute your own username.

## What lives where

| What | Where | Why |
|---|---|---|
| Code, configs, weather CSV | laptop repo → `~/physiheat` on cluster | small, backed up, quota-limited |
| SOLWEIG labels (`outputs/solweig`, ~15–25 GB) | `/scratch/$USER/physiheat/outputs/solweig` | read every epoch, purged without warning |
| Training runs (`best.pt`, `metrics_*.json`, logs) | `~/physiheat-runs/<run>/` | small (~30 MB each), must survive |
| Raw inputs (`data/raw/tiles`, ~50 MB) | laptop only for now | only needed for SOLWEIG runs, not training |

`/home` is backed up but has a quota; `/scratch` is big but can be purged at any time. Never put labels in `/home`,
never treat `/scratch` as storage for results.

## 1. First login (once)

```bash
ssh <user>@10.1.45.201
passwd                                  # change the initial password now
lfs quota -u $USER /home                # how much home quota you have
sacctmgr show assoc user=$USER format=User,Account,QOS,DefaultQOS   # which class: course / rfphd / ...
df -h /scratch; lfs quota -u $USER /scratch
```

The course class allows 30 GPU-hours per month, 1 GPU, 4 h per job. An RTX 24 GB slice costs 0.50 credits per
hour, so a whole training run below (~0.5 h) is ~0.25 credits.

## 2. Copy code and labels from the laptop (Git Bash)

Commit first — the script streams `HEAD`, not your working tree:

```bash
git status                      # commit or stash everything
bash scripts/cluster/sync_to_hpc.sh <user>
```

It streams (nothing large is written to the laptop disk):

1. `git archive HEAD` → `~/physiheat`,
2. `data/processed/era5_delhi_2024_amj_sun.csv` → `~/physiheat/data/processed/` (sun angles precomputed, so the
   cluster never needs solweig),
3. `tar -czf - outputs/solweig | ssh ... tar -x` → `/scratch/<user>/physiheat/outputs/solweig`.

Run the SOLWEIG batch for val/test splits *before* the last sync so the whole dataset moves in one go; afterwards
re-sync after each new batch (labels are skipped by the trainer only if files exist — re-extraction is cheap).

## 3. Build the Python environment (once)

```bash
module load python
python3 -m venv --system-site-packages ~/envs/physiheat
source ~/envs/physiheat/bin/activate
pip install --upgrade pip
pip install -r ~/physiheat/requirements-hpc.txt     # lightgbm, rasterio, pandas, ... no torch, no solweig
python -c "import torch; print(torch.__version__)"  # comes from the module, must import
```

Do **not** `pip install torch`: the module's build matches the cluster drivers. `--system-site-packages` is what
lets the venv see it. Optional: `pip install solweig==0.1.0b104` later only if you generate tree scenarios or run
SOLWEIG on the cluster; training does not need it.

## 4. Verify

```bash
cd ~/physiheat && source scripts/cluster/env.sh
pytest -q tests                         # solweig-dependent test skips itself; torch tests run here
srun --partition=rtx --cpus-per-task=2 --mem=8G --time=00:30:00 --pty bash
# in that shell:
cd ~/physiheat && source scripts/cluster/env.sh
python scripts/06_check_dataset.py --root /scratch/$USER/physiheat/outputs/solweig \
  --weather data/processed/era5_delhi_2024_amj_sun.csv
exit
```

`06_check_dataset.py` prints coverage per cell, the no-leak check, value ranges and patch throughput. Expect
"no-leak check passed" and "DATASET CHECK PASSED".

## 5. Run the training jobs

Each script is self-contained (loads the module, activates the venv, sets `PYTHONPATH`). Submit from `~/physiheat`.
Both scripts pass `--account=msai-ai-dl`, the course allocation (QOS `course`); drop or change it if your
`sacctmgr show assoc user=$USER` lists a different account.

```bash
# one-batch overfit smoke first (few minutes on the GPU slice, also checks the GPU path)
EPOCHS=5 BATCH_SIZE=8 RUN=$HOME/physiheat-runs/smoke \
  sbatch scripts/cluster/job_train.sh physiheat tmrt --limit 8 --cells val

# the real runs (RTX 24 GB slice, 2 h ceiling)
sbatch scripts/cluster/job_train.sh physiheat tmrt
sbatch scripts/cluster/job_train.sh physiheat utci
sbatch scripts/cluster/job_train.sh schrodi  tmrt
sbatch scripts/cluster/job_train.sh physiheat tmrt --no-film        # ablations
sbatch scripts/cluster/job_train.sh physiheat tmrt --no-shadow       # no shadow at all: also drops the prior,
                                                                     # which is computed from the shadow map
sbatch scripts/cluster/job_train.sh physiheat tmrt --no-residual

# classical baseline (CPU node)
sbatch scripts/cluster/job_lightgbm.sh
```

Both trainers train and evaluate on the `baseline` scenario only, so tree variants on disk never enter the
comparison table. To add variants to training (augmentation), pass `--train-scenarios all`; evaluation stays
baseline-only and the tree-scenario deltas are scored separately (phase 5).

Watch and clean up:

```bash
squeue -u $USER; squeue -u $USER --start
tail -f physiheat-train-*.out
scancel <jobid>
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqTRES,ExitCode
```

Rough costs: 15 tiles × 22 days × 12 h ≈ 4 000 maps per epoch; a 128 px patch per map, batch 16. A base-32 U-Net
should take ~1–2 min per epoch on the 24 GB slice, so `--epochs 30` fits comfortably in one 2 h job. If it does
not, lower `--per-sample` or `--epochs` and use `--resume` in the next job.

## 6. Collect results

Checkpoints and metrics are written under `~/physiheat-runs/<run>/` (in `/home`), so they survive. Pull them back:

```bash
# from the laptop, Git Bash
scp -r <user>@10.1.45.201:'~/physiheat-runs/physiheat-tmrt-*' outputs/models/
```

The Streamlit app reads saved outputs only; it needs `best.pt`, `metrics_*.json` and the small `norm.json`.

## 7. Freeing the laptop

After the sync reports the same size on both ends (`du -sh`), the local `outputs/solweig` (~15–25 GB) can be
deleted. Keep `data/raw/tiles` (small) and the weather CSV; they are needed to regenerate labels. The repo stays
on the laptop for editing: commit, then re-run `sync_to_hpc.sh`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Invalid qos specification` | ask HPC staff to check your scheduler association |
| `QOS policy violation` | course class: max 4 h, 1 GPU, 2 queued jobs — reduce and resubmit |
| `Invalid generic resource` | use an exact request: `--gres=gpu:1g.24gb:1` |
| `OUT_OF_MEMORY` | raise `--mem` above the previous job's `MaxRSS` |
| `CUDA out of memory` | lower `--batch-size` (GPU memory is not `--mem`) |
| Empty `.out` file | the script died before printing; check `logs`/`%x-%j.out` and run the command under `srun` to see the error |
| `ModuleNotFoundError: torch` | you forgot `module load python` or created the venv without `--system-site-packages` |
| `$'\r': command not found` | the script acquired CRLF endings; `.gitattributes` forces LF, so re-checkout or `sed -i 's/\r$//' scripts/cluster/*.sh` |
| Scratch files vanished | `/scratch` is purged; re-run `sync_to_hpc.sh` and copy any results to `/home` immediately |

When asking the HPC team for help, send: username, job ID, the full script, exact error, `sacct -j <jobid>`, and
expected vs actual behaviour. Tickets: helpdesk; large allocation/quota requests: hpc.admin@plaksha.edu.in.
