#!/bin/bash
#SBATCH --job-name=physiheat-lgbm
#SBATCH --account=msai-ai-dl
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# Per-pixel LightGBM baseline on the shared split.
# Usage: sbatch scripts/cluster/job_lightgbm.sh
set -euo pipefail
cd "$HOME/physiheat"
source scripts/cluster/env.sh

DATA=/scratch/$USER/physiheat/outputs/solweig
WEATHER=data/processed/era5_delhi_2024_amj_sun.csv
RUN=${RUN:-$HOME/physiheat-runs/lightgbm-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$RUN"

python scripts/08_train_lightgbm.py --root "$DATA" --weather "$WEATHER" --outdir "$RUN" \
  --pixels-per-map "${PIXELS:-500}" --num-boost-round "${ROUNDS:-400}"
