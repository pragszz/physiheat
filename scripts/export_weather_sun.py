"""Export the ERA5 table with sun_alt/sun_az so training machines do not need solweig.
Run once on the laptop after installing the demo requirements; the HPC only reads the CSV.
Usage: python scripts/export_weather_sun.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.physics import weather as wx

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default=str(config.WEATHER_CSV))
ap.add_argument("--out", default=str(config.WEATHER_CSV.with_name(config.WEATHER_CSV.stem + "_sun.csv")))
a = ap.parse_args()

t = wx.load_weather(Path(a.inp))
assert {"sun_alt", "sun_az"} <= set(t.columns), "sun angles were not added"
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(out, index=False)
print(f"{len(t)} rows, {t.time_ist.min()} .. {t.time_ist.max()} -> {out}")
