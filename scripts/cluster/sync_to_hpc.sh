#!/bin/bash
# Move the code and SOLWEIG labels to the Plaksha HPC. Streams everything over ssh,
# so nothing large is written to the laptop disk. Safe to re-run: tar overwrites files.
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
# keepalive so a long label stream is not dropped by an idle-timeout on the network
SSHOPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=10)
# DOMAIN=freiburg bash scripts/cluster/sync_to_hpc.sh <user>   streams the Stage 1 labels and forcing instead
if [ "${DOMAIN:-delhi}" = "freiburg" ]; then
  # Freiburg labels live outside the (iCloud-synced) repo: $PHYSIHEAT_DATA/outputs/solweig_freiburg
  BASE=${PHYSIHEAT_DATA:-$HOME/physiheat-data}; LABELS=outputs/solweig_freiburg; WEATHER=data/processed/freiburg_forcing.csv
else
  BASE=.; LABELS=outputs/solweig; WEATHER=data/processed/era5_delhi_2024_amj_sun.csv
fi

[ -d "$BASE/$LABELS" ] || { echo "$BASE/$LABELS not found: run the batch first"; exit 1; }
[ -f "$WEATHER" ] || { echo "$WEATHER not found (Delhi: scripts/export_weather_sun.py; Freiburg: scripts/10_freiburg_prepare.py)"; exit 1; }
git diff-index --quiet HEAD -- || { echo "uncommitted changes: commit first, the repo archive is built from HEAD"; exit 1; }

echo "[1/3] repo (git archive HEAD) -> ~/physiheat"
git archive --format=tar.gz HEAD | ssh "${SSHOPTS[@]}" "$USER_HPC@$HOST" 'mkdir -p ~/physiheat && tar -xzf - -C ~/physiheat'
cat "$WEATHER" | ssh "${SSHOPTS[@]}" "$USER_HPC@$HOST" \
  "mkdir -p ~/physiheat/data/processed && cat > ~/physiheat/$WEATHER"

echo "[2/3] labels -> $DIR/$LABELS (streamed, no local copy)"
# TIFFs are already deflate-compressed; skip gzip (it only wastes CPU) and stream raw tar
# COPYFILE_DISABLE: macOS tar would otherwise add ._*.tif AppleDouble files for extended attributes
COPYFILE_DISABLE=1 tar -cf - -C "$BASE" "$LABELS" | ssh "${SSHOPTS[@]}" "$USER_HPC@$HOST" "mkdir -p $DIR && tar -xf - -C $DIR"

echo "[3/3] verifying file sizes of every label .tif and static.npz (a count alone misses truncated files)"
# "<size> <path relative to outputs/solweig>", one per line. GNU find has -printf; macOS/BSD find does not.
list_local() {
  if find /dev/null -maxdepth 0 -printf '' >/dev/null 2>&1; then
    find "$BASE/$LABELS" \( -name '*.tif' -o -name 'static.npz' \) ! -name '._*' -printf '%s %P\n'
  else
    (cd "$BASE/$LABELS" && find . \( -name '*.tif' -o -name 'static.npz' \) ! -name '._*' -exec stat -f '%z %N' {} + | sed 's| \./| |')
  fi | LC_ALL=C sort
}
LOCAL=$(list_local)
REMOTE=$(ssh "${SSHOPTS[@]}" "$USER_HPC@$HOST" \
  "cd $DIR/$LABELS && find . \\( -name '*.tif' -o -name 'static.npz' \\) ! -name '._*' -printf '%s %P\n' | LC_ALL=C sort")
# Check only the files sent now: the cluster may hold more (earlier batches whose local copies were deleted,
# docs/hpc_runbook.md section 7), and those extra files are not an error.
BAD=$(LC_ALL=C comm -23 <(printf '%s\n' "$LOCAL") <(printf '%s\n' "$REMOTE"))
if [ -n "$BAD" ]; then
  echo "MISMATCH: $(printf '%s\n' "$BAD" | wc -l | tr -d ' ') local files missing or a different size on the cluster;"
  echo "re-run this script (it overwrites the files it sends). First few, as '<local size> <path>':"
  printf '%s\n' "$BAD" | head -20
  exit 1
fi
echo "  all $(printf '%s\n' "$LOCAL" | wc -l | tr -d ' ') local files match the cluster by size" \
     "($(printf '%s\n' "$REMOTE" | wc -l | tr -d ' ') there in total)"
echo "done: $(ssh "${SSHOPTS[@]}" "$USER_HPC@$HOST" "du -sh $DIR ~/physiheat | tr '\n' ' '")"
echo "Next: ssh $USER_HPC@$HOST, then follow docs/hpc_runbook.md"
