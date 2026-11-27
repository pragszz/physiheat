#!/bin/bash
#SBATCH --job-name=physiheat-train
#SBATCH --account=msai-ai-dl
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# --account selects the course allocation (QOS course, 30 GPU-h/month, 4 h max). Drop or change it if you
# submit under another account; check with: sacctmgr show assoc user=$USER format=User,Account,QOS,DefaultQOS
#
# Usage:  sbatch scripts/cluster/job_train.sh physiheat tmrt [extra 09_train_unet.py flags]
#         sbatch scripts/cluster/job_train.sh physiheat tmrt --no-film          # ablation
#         sbatch scripts/cluster/job_train.sh schrodi  tmrt
# Env:    EPOCHS=30 BATCH_SIZE=16 RUN=~/physiheat-runs/my-run
set -euo pipefail
MODEL=${1:-physiheat}
TARGET=${2:-tmrt}
shift 2 || true

cd "$HOME/physiheat"
source scripts/cluster/env.sh

DATA=/scratch/$USER/physiheat/outputs/solweig
WEATHER=data/processed/era5_delhi_2024_amj_sun.csv
RUN=${RUN:-$HOME/physiheat-runs/${MODEL}-${TARGET}-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$RUN"

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
echo "[job] labels $DATA -> run $RUN"

python scripts/09_train_unet.py --model "$MODEL" --target "$TARGET" \
  --root "$DATA" --weather "$WEATHER" --outdir "$RUN" \
  --epochs "${EPOCHS:-30}" --batch-size "${BATCH_SIZE:-16}" --num-workers 8 --resume "$@"
