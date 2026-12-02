#!/bin/bash
#SBATCH --job-name=physiheat-fr-lgbm
#SBATCH --account=msai-ai-dl
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#
# Stage 1 (Freiburg) per-pixel LightGBM baseline (CPU only, no GPU requested) on configs/splits_freiburg.yaml.
# Features: the 17 Freiburg input layers + hourly shadow + 9 weather values; one booster each for Tmrt and UTCI.
# NOT submitted automatically: the team submits it by hand (docs/stage1_freiburg_guide.md).
#
# Usage:  sbatch scripts/cluster/job_lightgbm_freiburg.sh
# Env:    PIXELS=500 (pixels sampled per training map)  ROUNDS=400  SEED=0  RUN=~/physiheat-runs/<name>
set -euo pipefail
cd "$HOME/physiheat"
source scripts/cluster/env.sh
export PHYSIHEAT_DOMAIN=freiburg

DATA=/scratch/$USER/physiheat/outputs/solweig_freiburg
WEATHER=data/processed/freiburg_forcing.csv
RUN=${RUN:-$HOME/physiheat-runs/freiburg-lightgbm-s${SEED:-0}-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$RUN"
echo "[job] LightGBM labels $DATA -> run $RUN"

python scripts/08_train_lightgbm.py --root "$DATA" --weather "$WEATHER" --outdir "$RUN" \
  --pixels-per-map "${PIXELS:-500}" --num-boost-round "${ROUNDS:-400}" --seed "${SEED:-0}"
