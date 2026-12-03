"""Stage 1: combine Freiburg runs over seeds into one table (mean ± sd). Reads metrics only; no torch, no training.

  python scripts/12_aggregate_seeds.py                     # reads results/freiburg/, writes RESULTS_seeds.md there
  python scripts/12_aggregate_seeds.py --results <folder>

A "variant" is a config plus every setting that differs from its preset in configs/model_ladder.yaml and the HPC job
defaults (C0: batch 32, 10 epochs; C1-C4: batch 16, 20 epochs). So C0 seed 0/1/2 are averaged together, while
"C0 ep20" (20 epochs), "C0 bs16 ep20" (matched updates) and "C4 no-shadow" stay separate rows.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CELLS = ["test_space", "test_time", "test"]
JOB_DEFAULTS = {"C0": {"batch_size": 32, "epochs": 10}}
OTHER_DEFAULTS = {"batch_size": 16, "epochs": 20}
# preset key in model_ladder.yaml -> (args key in metrics JSON, value of the args key that means "preset is on")
FLAGS = {"shadow": ("no_shadow", False), "residual": ("no_residual", False), "film": ("no_film", False),
         "landcover": ("no_landcover", False)}


def variant(d, ladder):
    cfg, a = d.get("config") or d["model"], d["args"]
    tags = []
    for k, v in JOB_DEFAULTS.get(cfg, OTHER_DEFAULTS).items():
        if a.get(k) != v:
            tags.append(f"{'bs' if k == 'batch_size' else 'ep'}{a.get(k)}")
    preset = ladder.get(cfg, {}).get("args", {})
    for k, (arg, on_value) in FLAGS.items():
        if k in preset and preset[k] and a.get(arg) != on_value:
            tags.append(f"no-{k}")
    for k in ("loss", "transformer"):
        if k in preset and a.get(k) != preset[k]:
            tags.append(f"{k}={a.get(k)}")
    if d.get("target", "tmrt") != "tmrt":
        tags.append(d["target"])
    return " ".join([cfg] + tags)


def fmt(xs, nd=2):
    xs = np.asarray(xs, float)
    return f"{xs.mean():.{nd}f}" if len(xs) == 1 else f"{xs.mean():.{nd}f} ± {xs.std(ddof=1):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "freiburg"))
    a = ap.parse_args()
    res = Path(a.results)
    ladder = yaml.safe_load((ROOT / "configs" / "model_ladder.yaml").read_text())
    groups = defaultdict(list)                       # variant -> list of (seed, {cell: all-metrics}, by_hour test)
    for f in sorted(glob.glob(str(res / "*" / "metrics_*.json"))):
        d = json.loads(Path(f).read_text())
        if d.get("domain") != "freiburg" or d.get("model") == "lightgbm":
            continue
        cells = {c: d["eval"][c]["all"] for c in CELLS if c in d["eval"]}
        hours = {h: v["mae"] for h, v in d["eval"].get("test", {}).get("by_hour", {}).items()}
        groups[variant(d, ladder)].append((d["args"]["seed"], cells, hours, Path(f).parent.name))
    lgbm = res / "lightgbm-s0" / "metrics.json"
    if lgbm.exists():
        d = json.loads(lgbm.read_text())
        groups["LightGBM"].append((0, {c: d["eval"][c]["targets"]["tmrt"]["all"] for c in CELLS if c in d["eval"]},
                                   {}, lgbm.parent.name))

    order = sorted(groups, key=lambda k: (k.startswith("LightGBM"), k))
    lines = ["# Stage 1 Freiburg, Tmrt: mean ± sd over seeds",
             "",
             f"Made by `scripts/12_aggregate_seeds.py` from `{(res.relative_to(ROOT) if res.is_relative_to(ROOT) else res).as_posix()}`. "
             "MAE in °C against SOLWEIG, roofs masked, daylight hours. sd is the sample standard deviation over seeds; "
             "a single value means one seed.",
             "",
             "| variant | seeds | test_space MAE | test_time MAE | **test MAE** | test RMSE | test R² |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in order:
        runs = groups[k]
        dup = len({s for s, *_ in runs}) != len(runs)
        seeds = ",".join(str(s) for s, *_ in sorted(runs, key=lambda r: r[0])) + (" (duplicate seed!)" if dup else "")
        get = lambda c, m: [r[1][c][m] for r in runs if c in r[1]]
        lines.append(f"| {k} | {seeds} | {fmt(get('test_space', 'mae'))} | {fmt(get('test_time', 'mae'))} | "
                     f"**{fmt(get('test', 'mae'))}** | {fmt(get('test', 'rmse'))} | {fmt(get('test', 'r2'), 3)} |")

    # every seed of variant A beats every seed of variant B in every test hour? (the per-hour consistency check)
    pairs = [("C2", "C0"), ("C2", "C0 ep20"), ("C2", "C0 bs16 ep20"), ("C4", "C4 no-shadow")]
    checks = []
    for x, y in pairs:
        if x in groups and y in groups and groups[x][0][2] and groups[y][0][2]:
            hrs = groups[x][0][2].keys()
            worst_x = {h: max(r[2][h] for r in groups[x]) for h in hrs}
            best_y = {h: min(r[2][h] for r in groups[y]) for h in hrs}
            wins = sum(worst_x[h] < best_y[h] for h in hrs)
            checks.append(f"- {x} vs {y}: the worst {x} seed beats the best {y} seed in {wins} of {len(hrs)} test hours.")
    if checks:
        lines += ["", "## Per-hour consistency (`test` cell)", ""] + checks
    lines += ["", "## Runs used", ""] + [f"- {k}: " + ", ".join(r[3] for r in groups[k]) for k in order]
    out = res / "RESULTS_seeds.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
