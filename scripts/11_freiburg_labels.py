"""Stage 1, step 2: regenerate the SOLWEIG Tmrt / shadow / UTCI labels for the Freiburg split.

  PHYSIHEAT_DOMAIN=freiburg python scripts/11_freiburg_labels.py --cells train val test         # what training needs
  PHYSIHEAT_DOMAIN=freiburg python scripts/11_freiburg_labels.py --cells test_space test_time    # extra eval cells
  PHYSIHEAT_DOMAIN=freiburg python scripts/11_freiburg_labels.py --areas 414000_5318000 --days 2019-07-24  # timing

Existing outputs are skipped, so an interrupted batch resumes. Every day passes the tree-shade guard
(solweig_runner.check_shade, AGENTS.md section 8.1). Output: outputs/solweig_freiburg/<area>/baseline/<day>/...
On a Slurm array, --shard i/n processes every n-th area starting at i.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if os.environ.get("PHYSIHEAT_DOMAIN", "").lower() != "freiburg":
    sys.exit("run with PHYSIHEAT_DOMAIN=freiburg")
from physiheat import config
from physiheat.physics import solweig_runner as run
from physiheat.physics import weather as wx

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["train", "val", "test"], choices=list(config.CELLS))
    ap.add_argument("--areas", nargs="+", help="restrict to these areas")
    ap.add_argument("--days", nargs="+", help="restrict to these days")
    ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles areas i, i+n, ...")
    a = ap.parse_args()
    s = config.load_splits()
    hours = tuple(s["days"]["hours_ist"])
    work = {}                                            # area -> set of days
    for cell in a.cells:
        tg, dg = config.CELLS[cell]
        for area in s["tiles"][tg]:
            work.setdefault(area, set()).update(s["days"][dg])
    if a.areas:
        work = {k: v for k, v in work.items() if k in a.areas} or {k: set() for k in a.areas}
    if a.days:
        work = {k: (v & set(a.days)) if v else set(a.days) for k, v in work.items()}
    i, n = map(int, a.shard.split("/"))
    areas = sorted(work)[i::n]
    total = sum(len(work[k]) for k in areas)
    print(f"[labels] {len(areas)} areas, {total} area-days, hours {hours[0]:02d}-{hours[1]:02d} UTC -> {a.root}",
          flush=True)
    table, done, t_all = wx.load_weather(), 0, time.time()
    for area in areas:
        t0 = time.time()
        surface, lay = run.prepare(area, root=a.root)
        print(f"[labels] {area} prepare {time.time() - t0:5.1f} s", flush=True)
        for day in sorted(work[area]):
            t0 = time.time()
            did = run.run_day(area, day, surface, lay, table, root=a.root, hours=hours)
            done += 1
            el = time.time() - t_all
            print(f"[labels] {area} {day} {'done' if did else 'exists'} {time.time() - t0:5.1f} s   "
                  f"{done}/{total}, ~{el / done * (total - done) / 60:.0f} min left", flush=True)
    print(f"[labels] finished {done} area-days in {(time.time() - t_all) / 60:.1f} min")
