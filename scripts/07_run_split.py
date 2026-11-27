"""Run the baseline SOLWEIG grid (tiles x days) for whole splits with the shared runner.
Existing complete tile-days are skipped, so an interrupted run can simply be restarted.

Usage:
  python scripts/07_run_split.py --splits train val test
  python scripts/07_run_split.py --splits test --tiles seelampur --root outputs/solweig_sample

Writes one line per tile-day with its wall time, then a summary. Redirect stdout to a log file:
  python scripts/07_run_split.py --splits train val test > outputs/solweig_batch.log 2>&1
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.physics import solweig_runner as run
from physiheat.physics import weather as wx

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
ap.add_argument("--tiles", nargs="+", help="default: every tile in the chosen splits")
ap.add_argument("--days", nargs="+", help="default: every day in the chosen splits")
ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
a = ap.parse_args()

splits, table = config.load_splits(), wx.load_weather()
tiles = a.tiles or sorted({t for g in a.splits for t in splits["tiles"][g]})
days = a.days or sorted({d for g in a.splits for d in splits["days"][g]})
h0, h1 = splits["days"]["hours_ist"]
print(f"[batch] {len(tiles)} tiles x {len(days)} days x hours {h0}-{h1}, root {a.root}", flush=True)

t_start = time.time()
ran = skipped = 0
for i, tile in enumerate(tiles, 1):
    t0 = time.time()
    surface, lay = run.prepare(tile, root=a.root)
    print(f"[batch] {i:2d}/{len(tiles)} {tile:22s} prepare {time.time() - t0:5.1f} s", flush=True)
    for day in days:
        t0 = time.time()
        did = run.run_day(tile, day, surface, lay, table, root=a.root, hours=(h0, h1))
        ran += did
        skipped += not did
        print(f"[batch] {i:2d}/{len(tiles)} {tile:22s} {day} {'done' if did else 'exists'} "
              f"{time.time() - t0:5.1f} s", flush=True)

dt = time.time() - t_start
print(f"[batch] finished: {ran} tile-days run, {skipped} already on disk, {dt / 60:.1f} min, "
      f"{dt / max(ran, 1):.1f} s per tile-day", flush=True)
