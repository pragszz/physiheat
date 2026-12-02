"""Stage 1, step 1: turn the HTC-NN Freiburg archive into our inputs, split and weather table.

  PHYSIHEAT_DOMAIN=freiburg python scripts/10_freiburg_prepare.py --archive ~/Downloads/HTC-NN_data [--select]

--select   (first run only) chooses the days and validation areas and writes configs/splits_freiburg.yaml.
           Without it the existing yaml is reused, so the split never changes silently.
Always:    validates the DEM estimate, prepares every split area (data/raw/freiburg/<area>/) and writes the
           forcing table for the split days (data/processed/freiburg_forcing.csv).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if os.environ.get("PHYSIHEAT_DOMAIN", "").lower() != "freiburg":
    sys.exit("run with PHYSIHEAT_DOMAIN=freiburg")
from physiheat import config
from physiheat.data import freiburg as F

# Schrodi et al. (2023), lmb-freiburg/tree-planting utilities.py (MIT). TRAIN entries absent from the public
# archive (21 of 56) are dropped at --select time and listed in the yaml.
SCHRODI_TEST = ["414000_5318000", "413500_5316000", "409500_5316500", "414000_5320000", "414000_5315000"]
SCHRODI_TRAIN = [
    "402500_5313500", "402500_5314500", "403500_5316500", "404000_5316500", "404000_5318500", "404000_5319500",
    "404500_5315500", "405000_5315000", "405000_5315500", "405000_5318000", "406000_5318000", "407000_5315000",
    "409000_5316000", "409500_5317500", "409500_5318000", "410500_5314000", "410500_5315500", "410500_5316500",
    "410500_5320000", "411000_5314500", "411000_5318500", "411000_5322500", "411500_5314000", "411500_5316000",
    "411500_5317500", "412000_5318500", "412500_5314500", "412500_5317000", "413000_5315000", "413000_5315500",
    "413000_5316000", "413000_5316500", "413000_5319500", "413500_5314000", "413500_5314500", "413500_5317500",
    "413500_5319000", "414000_5313500", "414000_5316000", "414500_5312000", "414500_5314000", "414500_5315500",
    "414500_5316000", "414500_5317000", "414500_5317500", "414500_5318500", "414500_5319500", "414500_5320000",
    "415000_5317500", "415500_5314500", "415500_5315000", "416500_5314500", "416500_5315000", "417000_5315000",
    "417500_5315000", "417500_5316500"]
HOURS = [6, 17]          # UTC = 07-18 CET, 12 daylight maps per day like Delhi
N_TRAIN_DAYS, N_VAL_DAYS, N_TEST_DAYS = 22, 3, 3


def farthest_points(x, k, first):
    pick = [first]
    d = np.linalg.norm(x - x[first], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        pick.append(i)
        d = np.minimum(d, np.linalg.norm(x - x[i], axis=1))
    return pick


def select(archive):
    import pandas as pd
    areas_all = sorted(p.name for p in F.area_dir("x", archive).parent.iterdir() if p.is_dir())
    train = [a for a in SCHRODI_TRAIN if a in areas_all]
    missing = [a for a in SCHRODI_TRAIN if a not in areas_all]
    test = [a for a in SCHRODI_TEST if a in areas_all]
    if len(test) != 5:
        sys.exit(f"Schrodi test areas missing from archive: {set(SCHRODI_TEST) - set(test)}")
    # validation: 5 archive areas outside Schrodi's lists, with buildings, chosen with a fixed seed
    rng = np.random.default_rng(2026)
    pool = [a for a in areas_all if a not in SCHRODI_TRAIN and a not in SCHRODI_TEST]
    val = []
    for a in rng.permutation(pool):
        lcc, _ = F._read(F.area_dir(a, archive) / "r.LCC.tif")
        if (lcc == F.BUILDING).mean() >= 0.05:
            val.append(str(a))
        if len(val) == 5:
            break
    # days: May-September 2019-2022, daytime stats
    t = F.forcing_table(archive)
    t = t[t.time_local.dt.month.between(5, 9) & t.time_local.dt.hour.between(*HOURS)]
    daily = t.groupby(t.time_local.dt.date).agg(ta_max=("ta", "max"), rad=("global_rad", "sum"), n=("ta", "size"))
    daily = daily[daily.n == HOURS[1] - HOURS[0] + 1]
    daily.index = daily.index.map(str)
    hottest = daily.sort_values("ta_max", ascending=False)
    test_days, buffer = [], set()
    for d in hottest.index:                       # 3 hottest days, not adjacent to each other
        if d in buffer:
            continue
        test_days.append(d)
        day = pd.Timestamp(d)
        buffer |= {str((day + pd.Timedelta(days=k)).date()) for k in (-1, 1)}
        buffer.add(d)
        if len(test_days) == N_TEST_DAYS:
            break
    excluded = sorted(buffer - set(test_days))
    rest = daily.drop([d for d in daily.index if d in buffer])
    x = ((rest[["ta_max", "rad"]] - rest[["ta_max", "rad"]].mean()) / rest[["ta_max", "rad"]].std()).to_numpy()
    first = int(np.argmax(rest.ta_max.to_numpy()))
    pick = farthest_points(x, N_TRAIN_DAYS + N_VAL_DAYS, first)
    chosen = rest.index[pick].tolist()
    val_days = sorted(chosen[1::(N_TRAIN_DAYS + N_VAL_DAYS) // N_VAL_DAYS][:N_VAL_DAYS])
    train_days = sorted(d for d in chosen if d not in val_days)
    info = {d: {"ta_max_C": round(float(daily.ta_max[d]), 1), "rad_Wh_m2": round(float(daily.rad[d]))}
            for d in sorted(train_days + val_days + test_days)}
    doc = {
        "domain": "freiburg",
        "days": {"hours_local": HOURS, "train": train_days, "val": val_days, "test": sorted(test_days),
                 "buffer_excluded": excluded,
                 "decided": "scripts/10_freiburg_prepare.py --select: May-Sep 2019-2022, 3 hottest non-adjacent "
                            "days held out (+/-1 day buffer), train/val by farthest-point sampling on daily "
                            "max Ta and daytime radiation", "stats": info},
        "tiles": {"train": train, "val": val, "test": test,
                  "schrodi_train_missing_from_archive": missing,
                  "decided": "Schrodi et al. 2023 TRAIN/TEST areas (utilities.py); val = 5 other archive areas "
                             "with >= 5 % buildings, seed 2026"}}
    config.SPLITS_YAML.write_text("# Stage 1 Freiburg split. Hours are UTC (the forcing's own time).\n"
                                  + yaml.safe_dump(doc, sort_keys=False))
    print(f"[select] wrote {config.SPLITS_YAML}: {len(train)} train / {len(val)} val / {len(test)} test areas; "
          f"{len(train_days)} / {len(val_days)} / {len(test_days)} days; test days {sorted(test_days)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=str(config.HTCNN_ARCHIVE))
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    print("[dem] estimate vs real DEM on the one area that has it:", F.validate_dem(a.archive))
    if a.select or not config.SPLITS_YAML.exists():
        select(a.archive)
    s = config.load_splits()
    areas = s["tiles"]["train"] + s["tiles"]["val"] + s["tiles"]["test"]
    for i, area in enumerate(areas, 1):
        m = F.prepare_area(area, a.archive)
        print(f"[prep] {i:2d}/{len(areas)} {area} dem={m['dem'][:9]} bldg={m['building_share']:.2f} "
              f"canopy={m['canopy_share']:.2f} relief={m['relief_m']:.0f} m lcc={m['lcc_codes']}", flush=True)
    days = s["days"]["train"] + s["days"]["val"] + s["days"]["test"]
    t = F.forcing_table(a.archive, days)
    config.WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(config.WEATHER_CSV, index=False)
    print(f"[forcing] {len(t)} rows ({len(days)} days) -> {config.WEATHER_CSV}")
