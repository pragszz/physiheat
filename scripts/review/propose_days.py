"""Propose simulation days from the ERA5 table, as a STARTING POINT for a human to review.

Rules (AGENTS.md §5 and §9):
  - test  = the 3 hottest days (daily max Ta); their +-1 neighbours are kept out of train/val,
            because consecutive heatwave days have near-identical weather (leakage).
  - val   = 3 days near the 85th / 50th / 15th percentile of daily max Ta (for model selection).
  - train = ~22 days chosen by farthest-point sampling on standardised daily max Ta, daytime
            radiation, daytime humidity and date: each new day is the one least like the days
            already picked, so hot/mild, clear/dull, dry/humid days and the whole season are covered
            (a tercile grid missed the few truly dull days and left mid-May empty).
  - scenario days (tree variants) = the 3 test days + the hottest and the dullest train day.

Usage:  python scripts/review/propose_days.py [--n-train 22]
Writes: outputs/review/day_stats.csv, outputs/review/day_proposal.png, prints a splits.yaml snippet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "processed" / "era5_delhi_2024_amj.csv"
OUT = ROOT / "outputs" / "review"


def daily_stats(df):
    df = df.copy()
    df["date"] = df.time_ist.dt.date
    day = df[df.time_ist.dt.hour.between(7, 18)]                       # the hours we simulate
    s = pd.DataFrame({
        "ta_max": df.groupby("date").ta.max(),
        "ta_mean_day": day.groupby("date").ta.mean(),
        "rad_day_Wh_m2": day.groupby("date").global_rad.sum(),           # 07-18 IST, W/m2 x 1 h
        "rh_mean_day": day.groupby("date").rh.mean(),
        "ws_mean_day": day.groupby("date").ws.mean(),
        "rain_day_mm": day.groupby("date").rain.sum(),
    }).round(2)
    s.index = pd.to_datetime(s.index)
    return s


def spread_pick(dates, k):
    """k dates evenly spaced through a sorted list."""
    dates = sorted(dates)
    if k >= len(dates):
        return dates
    idx = np.round(np.linspace(0, len(dates) - 1, k)).astype(int)
    return [dates[i] for i in idx]


def propose(s, n_train=22):
    role = pd.Series("unused", index=s.index)
    test = list(s.ta_max.nlargest(3).index)
    role[test] = "test"
    buffer = {d + pd.Timedelta(days=k) for d in test for k in (-1, 1)} - set(test)
    buffer &= set(s.index)
    role[list(buffer)] = "buffer"
    pool = s[role == "unused"]
    val = []
    for q in (0.85, 0.5, 0.15):
        target = pool.ta_max.quantile(q)
        cand = pool.drop(val, errors="ignore")
        val.append((cand.ta_max - target).abs().idxmin())
    role[val] = "val"
    pool = s[role == "unused"]
    feats = pd.DataFrame({"ta": pool.ta_max, "rad": pool.rad_day_Wh_m2, "rh": pool.rh_mean_day,
                          "date": (pool.index - pool.index[0]).days.astype(float)}, index=pool.index)
    z = ((feats - feats.mean()) / feats.std()).to_numpy(copy=True)
    z[:, 3] *= 0.7                                                      # date matters a bit less than weather
    picked = [int(np.argmax(feats.ta.to_numpy()))]                      # start from the hottest pool day
    dist = np.linalg.norm(z - z[picked[0]], axis=1)
    while len(picked) < min(n_train, len(pool)):
        nxt = int(np.argmax(dist))
        picked.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(z - z[nxt], axis=1))
    train = list(pool.index[picked])
    role[train] = "train"
    tr = s.loc[train]
    scenario = test + [tr.ta_max.idxmax(), tr.rad_day_Wh_m2.idxmin()]
    out = s.assign(role=role, scenario=s.index.isin(scenario))
    return out


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red", "buffer": "tab:gray", "unused": "lightgray"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for r, c in col.items():
        d = out[out.role == r]
        ax[0].scatter(d.ta_max, d.rad_day_Wh_m2, c=c, label=f"{r} ({len(d)})", s=40, edgecolor="k", linewidth=.3)
        ax[1].scatter(d.index, d.ta_max, c=c, s=40, edgecolor="k", linewidth=.3)
    sc = out[out.scenario]
    ax[0].scatter(sc.ta_max, sc.rad_day_Wh_m2, facecolor="none", edgecolor="k", s=140, label="tree-scenario day")
    ax[0].set_xlabel("daily max air temperature (°C)"); ax[0].set_ylabel("solar radiation 07-18 IST (Wh/m²)")
    ax[0].legend(fontsize=8); ax[0].set_title("Proposed days: temperature vs radiation")
    ax[1].set_ylabel("daily max air temperature (°C)"); ax[1].set_title("Proposed days through the season")
    fig.savefig(path, dpi=100)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=22)
    a = ap.parse_args()
    df = pd.read_csv(CSV, parse_dates=["time_ist"])
    out = propose(daily_stats(df), a.n_train)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "day_stats.csv", index_label="date")
    plot(out, OUT / "day_proposal.png")
    fmt = lambda r: "[" + ", ".join(d.strftime("%Y-%m-%d") for d in out.index[r]) + "]"
    print(out.role.value_counts().to_string())
    print(f"\nwrote {OUT / 'day_stats.csv'} and {OUT / 'day_proposal.png'}\n")
    print("# --- proposed snippet for configs/splits.yaml (review before using) ---")
    print("days:")
    print(f"  train: {fmt(out.role == 'train')}")
    print(f"  val: {fmt(out.role == 'val')}")
    print(f"  test: {fmt(out.role == 'test')}")
    print(f"  buffer_excluded: {fmt(out.role == 'buffer')}   # neighbours of test days, not used")
    print(f"  scenario: {fmt(out.scenario)}   # days that also get the ~10 tree variants")
    print("  hours_ist: [7, 18]")
