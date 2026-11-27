"""Run SOLWEIG for some tiles and days with the shared runner (existing outputs are skipped).
Usage: python scripts/05_run_solweig.py --tiles seelampur mundka --days 2024-06-17 [--root outputs/solweig_sample]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.physics import solweig_runner as run
from physiheat.physics import weather as wx

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="+", required=True)
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
    a = ap.parse_args()
    table = wx.load_weather()
    for tile in a.tiles:
        t0 = time.time()
        surface, lay = run.prepare(tile, root=a.root)
        print(f"[run] {tile:20s} prepare {time.time() - t0:5.1f} s", flush=True)
        for day in a.days:
            t0 = time.time()
            did = run.run_day(tile, day, surface, lay, table, root=a.root)
            print(f"[run] {tile:20s} {day} {'done' if did else 'exists'} {time.time() - t0:5.1f} s", flush=True)
