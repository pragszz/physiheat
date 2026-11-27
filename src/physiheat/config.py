"""Paths, tile list and split loading/validation shared by the whole pipeline."""
import itertools
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TILE_DIR = ROOT / "data" / "raw" / "tiles"
WEATHER_CSV = ROOT / "data" / "processed" / "era5_delhi_2024_amj.csv"
SOLWEIG_ROOT = ROOT / "outputs" / "solweig"
CACHE_ROOT = ROOT / "data" / "processed" / "solweig_cache"
LAT, LON, UTC_OFFSET = 28.61, 77.21, 5.5

# name -> (tile group, day group). "test" (unseen tiles on unseen days) is the headline result.
CELLS = {"train": ("train", "train"), "val": ("val", "val"), "test": ("test", "test"),
         "test_space": ("test", "train"),     # unseen tiles, days seen in training
         "test_time": ("train", "test")}      # seen tiles, unseen days


def load_tiles(path=ROOT / "configs" / "tiles.yaml"):
    with open(path, encoding="utf-8") as f:
        return {t["name"]: t for t in yaml.safe_load(f)["tiles"]}


def load_splits(path=ROOT / "configs" / "splits.yaml"):
    with open(path, encoding="utf-8") as f:
        s = yaml.safe_load(f)
    for group in ("tiles", "days"):
        for k in ("train", "val", "test"):
            s[group][k] = [str(x) for x in s[group][k]]
    validate_splits(s)
    return s


def validate_splits(s):
    """Raise if any tile or day sits in two groups, or an excluded day is used."""
    for group in ("tiles", "days"):
        sets = {k: set(s[group][k]) for k in ("train", "val", "test")}
        for a, b in itertools.combinations(sets, 2):
            if sets[a] & sets[b]:
                raise ValueError(f"{group} in both {a} and {b}: {sorted(sets[a] & sets[b])}")
        for k, v in sets.items():
            if not v:
                raise ValueError(f"{group}.{k} is empty")
            if len(v) != len(s[group][k]):
                raise ValueError(f"{group}.{k} has duplicates")
    used = set().union(*(s["days"][k] for k in ("train", "val", "test")))
    excluded = {str(d) for d in s["days"].get("buffer_excluded", [])}
    if used & excluded:
        raise ValueError(f"buffer_excluded days are used: {sorted(used & excluded)}")
