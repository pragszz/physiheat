#!/bin/bash
#SBATCH --job-name=physiheat-fr
#SBATCH --account=msai-ai-dl
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#
# Stage 1 (Freiburg) training of one rung of the ladder in configs/model_ladder.yaml.
# NOT submitted automatically: the team submits these by hand (docs/stage1_freiburg_guide.md, step 6).
#
# Usage:  sbatch scripts/cluster/job_train_freiburg.sh C0 0          # Config 0 (Schrodi baseline), seed 0
#         sbatch scripts/cluster/job_train_freiburg.sh C4 1          # Config 4, seed 1
#         sbatch scripts/cluster/job_train_freiburg.sh C4 0 --no-residual     # ablation of C4
# Env:    EPOCHS (defaults: 10 for C0, 20 otherwise)  BATCH_SIZE (defaults: 32 for C0, 16 otherwise)  RUN=~/physiheat-runs/<name>
# Course QOS: max 2 queued jobs, 4 h each. If a run hits the wall time, resubmit into the SAME folder:
#         RUN=~/physiheat-runs/<that-run> sbatch scripts/cluster/job_train_freiburg.sh C4 0 --resume
#         (continues from last.pt: weights, optimiser, LR schedule, epoch)
set -euo pipefail
CONFIG=${1:?usage: job_train_freiburg.sh <C0..C4> <seed> [extra flags]}
SEED=${2:-0}
shift $(( $# >= 2 ? 2 : $# ))      # everything after <config> <seed> goes to the trainer

cd "$HOME/physiheat"
source scripts/cluster/env.sh
export PHYSIHEAT_DOMAIN=freiburg

DATA=/scratch/$USER/physiheat/outputs/solweig_freiburg
WEATHER=data/processed/freiburg_forcing.csv
RUN=${RUN:-$HOME/physiheat-runs/freiburg-${CONFIG}-s${SEED}-$(date +%Y%m%d-%H%M%S)}
BS=${BATCH_SIZE:-$([ "$CONFIG" = "C0" ] && echo 32 || echo 16)}
EP=${EPOCHS:-$([ "$CONFIG" = "C0" ] && echo 10 || echo 20)}     # C0: Schrodi et al. default 10 epochs
mkdir -p "$RUN"

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
echo "[job] $CONFIG seed $SEED labels $DATA -> run $RUN"

python scripts/09_train_unet.py --config "$CONFIG" --seed "$SEED" --patch 256 \
  --root "$DATA" --weather "$WEATHER" --outdir "$RUN" \
  --epochs "$EP" --batch-size "$BS" --num-workers 8 "$@"
