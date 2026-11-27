#!/bin/bash
# Move the code and SOLWEIG labels to the Plaksha HPC. Streams everything over ssh,
# so nothing large is written to the laptop disk.
#
# Run from the repo root in Git Bash on the campus network:
#   bash scripts/cluster/sync_to_hpc.sh <hpc-user>
#
# Layout it creates on the cluster:
#   ~/physiheat                        code (git archive of HEAD) + data/processed/*_sun.csv, a few MB
#   /scratch/<user>/physiheat/outputs  the labels, read every epoch, purged without warning
set -euo pipefail

USER_HPC=${1:?usage: bash scripts/cluster/sync_to_hpc.sh <hpc-user>}
HOST=${HPC_HOST:-10.1.45.201}
DIR=/scratch/$USER_HPC/physiheat

[ -d outputs/solweig ] || { echo "outputs/solweig not found: run the batch first"; exit 1; }
[ -f data/processed/era5_delhi_2024_amj_sun.csv ] || { echo "run scripts/export_weather_sun.py first"; exit 1; }
git diff-index --quiet HEAD -- || { echo "uncommitted changes: commit first, the repo archive is built from HEAD"; exit 1; }

echo "[1/3] repo (git archive HEAD) -> ~/physiheat"
git archive --format=tar.gz HEAD | ssh "$USER_HPC@$HOST" 'mkdir -p ~/physiheat && tar -xzf - -C ~/physiheat'
cat data/processed/era5_delhi_2024_amj_sun.csv | ssh "$USER_HPC@$HOST" \
  'mkdir -p ~/physiheat/data/processed && cat > ~/physiheat/data/processed/era5_delhi_2024_amj_sun.csv'

echo "[2/3] labels -> $DIR/outputs/solweig (streamed, no local copy)"
tar -czf - outputs/solweig | ssh "$USER_HPC@$HOST" "mkdir -p $DIR && tar -xzf - -C $DIR"

echo "[3/3] done: $(ssh "$USER_HPC@$HOST" "du -sh $DIR ~/physiheat | tr '\n' ' '")"
echo "Next: ssh $USER_HPC@$HOST, then follow docs/hpc_runbook.md"
