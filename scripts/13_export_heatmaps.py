"""Export predicted Tmrt heat maps (GeoTIFF) and comparison figures (PNG) from trained runs.

Inference only, no training: it runs on the laptop CPU in a few minutes. For every map of a cell (default `test`:
held-out areas on the held-out hot days) and every run it writes

  <out>/<run>/<area>/<day>/tmrt_pred_YYYYMMDD_HH00.tif   predicted Tmrt, deg C, roofs = NaN
  <out>/<run>/<area>/<day>/tmrt_err_YYYYMMDD_HH00.tif    prediction minus SOLWEIG, deg C, roofs = NaN

with the CRS and transform of the SOLWEIG label, so they overlay in QGIS. The SOLWEIG truth itself stays where it is:
<root>/<area>/baseline/<day>/tmrt/tmrt_YYYYMMDD_HH00.tif. It then draws one PNG per test area (rows: hours; columns:
SOLWEIG, each run, error of the last run) into --png-dir, small enough to commit.

Each model is rebuilt exactly as scripts/09_train_unet.py built it: arguments from the checkpoint, normalisation from
the run's norm.json, the physics prior from its metrics JSON. As a check, the MAE over the exported maps is printed
next to the MAE the training job reported; they must agree.

Usage, on the laptop, from the repo root:
  1. copy each run's checkpoint from the HPC into its results folder (*.pt is gitignored):
       rsync -av pragya.singhal.pg26@10.1.45.201:physiheat-runs/<run>/best.pt results/freiburg/<run>/
  2. run with a Python environment OUTSIDE the iCloud-synced Desktop (the repo .venv gets evicted to placeholders
     and torch then hangs on import), e.g. ~/physiheat-venv with torch numpy pandas rasterio matplotlib pyyaml:
       ~/physiheat-venv/bin/python scripts/13_export_heatmaps.py \
           --runs results/freiburg/freiburg-C0-s0-20261202-233241 results/freiburg/freiburg-C4-s0-20261203-052948
PHYSIHEAT_DOMAIN defaults to freiburg here.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PHYSIHEAT_DOMAIN", "freiburg")
import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.data import dataset as D
from physiheat.models import schrodi_network as SN
from physiheat.models.physiheat_unet import PhysiHeatUNet
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import STATIC, STATIC_ALL, out_path

CH = {k: i for i, k in enumerate(STATIC_ALL)}
LOCAL_OFFSET_H = 2 if config.DOMAIN == "freiburg" else 0     # Freiburg labels are UTC; summer local time is UTC+2


class Run:
    """One trained run folder: best.pt + norm.json + metrics_*.json, rebuilt as 09_train_unet.py built it."""

    def __init__(self, path, splits, dev, ckpt="best.pt"):
        self.path = Path(path)
        ck_path = self.path / ckpt
        if not ck_path.exists():
            raise FileNotFoundError(f"{ck_path} missing: copy it from the HPC first (see the usage at the top)")
        ck = torch.load(ck_path, map_location=dev)
        a = ck["args"]
        metrics = sorted(self.path.glob("metrics_*.json"))
        self.report = json.loads(metrics[0].read_text()) if metrics else {}
        prior = self.report.get("prior")
        self.norm = D.Normaliser.load(self.path / "norm.json", splits)
        self.model_kind, self.target, self.dev = a["model"], a.get("target", "tmrt"), dev
        self.name = a.get("config") or a["model"]
        if a.get("no_shadow") and self.name == "C4":     # C0-C3 never have shadow; only C4 without it is an ablation
            self.name += " no-shadow"
        self.label = f"{self.name} s{a.get('seed', 0)}"
        self.s_mean, self.s_std = (torch.as_tensor(v, device=dev) for v in np.array(self.norm.s["static"], np.float32).T)
        w_mean, w_std = np.array(self.norm.s["weather"], np.float32).T
        self.t_stats = tuple(self.norm.s[self.target])
        self.lc_codes = [1, 5, 6, 7] if ("land_cover" in CH and not a.get("no_landcover")) else []
        self.shadow_ch = 0 if a.get("no_shadow") else 1
        uses_prior = self.model_kind == "physiheat" and not a.get("no_residual") and not a.get("no_shadow")
        if uses_prior and not prior:
            raise ValueError(f"{self.path}: model uses the physics prior but its metrics JSON has no 'prior' entry")
        if self.model_kind == "schrodi":
            self.model = SN.ConvEncoderDecoder(input_channels=16, global_channels=9, dimension=a.get("dimension", 64))
        elif self.model_kind == "physiheat":
            p = prior if uses_prior else {}
            self.model = PhysiHeatUNet(
                spatial=len(STATIC) + len(self.lc_codes) + self.shadow_ch, temporal=9, base=a.get("base", 32),
                film=not a.get("no_film"), residual=uses_prior, k_sun=p.get("k_sun", 15.0),
                k_shade=p.get("k_shade", 0.0), weather_mean=w_mean, weather_std=w_std,
                attention=a.get("attention", False), coordconv=a.get("coordconv", False),
                transformer=a.get("transformer", 0), weather_bottleneck=a.get("weather_bottleneck", False))
        else:
            raise ValueError(f"model {self.model_kind!r} is not supported by this export")
        self.model.load_state_dict(ck["model"])
        self.model.to(dev).eval()
        self.reported_mae = {c: v["all"]["mae"] for c, v in self.report.get("eval", {}).items()}

    def _schrodi_spatial(self, raw, st):
        out = []
        for name in SN.SPATIAL_NAMES:
            src = st if name in SN.STANDARDISED else raw
            out.append(src[:, CH[name]:CH[name] + 1])
        return torch.cat(out, 1)

    def _ours_spatial(self, raw, st, sh):
        parts = [st[:, :len(STATIC)]]
        if self.lc_codes:
            lc = raw[:, CH["land_cover"]]
            parts.append(torch.stack([(lc == c).float() for c in self.lc_codes], 1))
        if self.shadow_ch:
            parts.append(sh)
        return torch.cat(parts, 1)

    @torch.no_grad()
    def predict(self, item):
        """item: one PatchDataset dict (raw, un-normalised). Returns the predicted map in deg C (H, W)."""
        raw = torch.as_tensor(item["static"], device=self.dev)[None]
        st = (raw - self.s_mean[:, None, None]) / self.s_std[:, None, None]
        sh = torch.as_tensor(item["shadow"], device=self.dev)[None]
        w = torch.as_tensor(item["weather"], device=self.dev)[None]
        if self.model_kind == "schrodi":
            pred = self.model(self._schrodi_spatial(raw, st), SN.temporal_from_ours(w), statistics=self.t_stats)
        else:
            pred = self.model(self._ours_spatial(raw, st, sh), w, sh)
        return pred[0, 0].float().cpu().numpy()


def write_tif(path, arr, profile):
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = {**profile, "driver": "GTiff", "count": 1, "dtype": "float32", "nodata": float("nan"),
            "compress": "deflate", "predictor": 3}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)


def figure(rows, labels, area, day, path):
    """rows: list of (hour, truth, [pred per run], open-ground mask). Columns: SOLWEIG, each run, last run's error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    ncol = 2 + len(labels)
    vals = np.concatenate([np.concatenate([t[m]] + [p[m] for p in ps]) for _, t, ps, m in rows])
    vmin, vmax = np.percentile(vals, [1, 99])
    heat = matplotlib.colormaps["inferno"].copy()
    heat.set_bad("#9a9a9a")                                     # roofs: grey, not part of any metric
    div = matplotlib.colormaps["RdBu_r"].copy()
    div.set_bad("#9a9a9a")
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.1 * ncol, 3.0 * len(rows) + 0.6), squeeze=False,
                             constrained_layout=True)
    for r, (hour, truth, preds, m) in enumerate(rows):
        imgs = [truth] + preds
        titles = ["SOLWEIG (truth)"] + [f"{lab} prediction" for lab in labels]
        for c, (img, title) in enumerate(zip(imgs, titles)):
            ax = axes[r, c]
            im = ax.imshow(np.where(m, img, np.nan), cmap=heat, vmin=vmin, vmax=vmax)
            mae = "" if c == 0 else f"\nMAE {np.abs(img[m] - truth[m]).mean():.2f} °C"
            ax.set_title(f"{title}{mae}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{hour:02d}:00 UTC\n({(hour + LOCAL_OFFSET_H) % 24:02d}:00 local)", fontsize=9)
        err = np.where(m, preds[-1] - truth, np.nan)
        ax = axes[r, ncol - 1]
        ie = ax.imshow(err, cmap=div, vmin=-10, vmax=10)
        ax.set_title(f"{labels[-1]} − SOLWEIG", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, :ncol - 1], shrink=0.6, label="Tmrt (°C)")
    fig.colorbar(ie, ax=axes[:, ncol - 1], shrink=0.6, label="error (°C), red = too hot")
    fig.suptitle(f"Tmrt, area {area}, {day} · 500 m × 500 m at 1 m · roofs grey (masked)", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders with best.pt, norm.json, metrics_*.json")
    ap.add_argument("--cell", default="test", choices=list(config.CELLS))
    ap.add_argument("--root", default=str(config.SOLWEIG_ROOT), help="SOLWEIG labels (the truth)")
    ap.add_argument("--weather", default=str(config.WEATHER_CSV))
    ap.add_argument("--out", default=str(config.ROOT / "outputs" / "heatmaps"), help="GeoTIFFs (not committed)")
    ap.add_argument("--png-dir", default=str(config.ROOT / "results" / "freiburg" / "heatmaps"))
    ap.add_argument("--png-day", help="day for the PNG panels (default: the hottest day of the cell)")
    ap.add_argument("--png-hours", nargs="+", type=int, default=[7, 11, 15], help="label hours (UTC for Freiburg)")
    ap.add_argument("--no-tif", action="store_true", help="only the PNG panels")
    ap.add_argument("--limit", type=int, help="only the first N maps (smoke test)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    splits, table = config.load_splits(), wx.load_weather(a.weather)
    runs = [Run(p, splits, a.device, a.ckpt) for p in a.runs]
    targets = {r.target for r in runs}
    if targets != {"tmrt"}:
        raise ValueError(f"this export draws Tmrt maps; got targets {targets}")
    samples, missing = D.build_index(a.cell, splits, a.root, scenarios=["baseline"])
    if missing:
        print(f"[warn] {len(missing)} {a.cell} area-days have no complete labels on disk and are skipped", flush=True)
    if not samples:
        sys.exit(f"no complete {a.cell} maps under {a.root}")
    if a.limit:
        samples = samples[:a.limit]
    days = sorted({s.day for s in samples})
    png_day = a.png_day or max(days, key=lambda d: max(wx.weather_vector(table, d, h)[0] for h in a.png_hours))
    if a.no_tif:                                   # figures only: skip the maps the PNGs don't show
        samples = [s for s in samples if s.day == png_day and s.hour in a.png_hours]
    print(f"[setup] {len(samples)} {a.cell} maps, {len(runs)} runs ({', '.join(r.label for r in runs)}), "
          f"device {a.device}; PNG day {png_day}, hours {a.png_hours} UTC", flush=True)

    ds = D.PatchDataset(samples, table, a.root)
    abs_err = {r.label: [0.0, 0] for r in runs}
    panels, t0 = {}, time.time()
    for i, s in enumerate(samples):
        item = ds[i]
        m = item["mask"][0]
        truth = item["tmrt"][0]
        with rasterio.open(out_path(a.root, s.tile, s.scenario, s.day, "tmrt", s.hour)) as f:
            profile = f.profile
        stamp = f"{s.day.replace('-', '')}_{s.hour:02d}00"
        preds = []
        for r in runs:
            p = r.predict(item)
            preds.append(p)
            abs_err[r.label][0] += float(np.abs(p[m] - truth[m]).sum())
            abs_err[r.label][1] += int(m.sum())
            if not a.no_tif:
                d = Path(a.out) / r.path.name / s.tile / s.day
                write_tif(d / f"tmrt_pred_{stamp}.tif", np.where(m, p, np.nan), profile)
                write_tif(d / f"tmrt_err_{stamp}.tif", np.where(m, p - truth, np.nan), profile)
        if s.day == png_day and s.hour in a.png_hours:
            panels.setdefault(s.tile, []).append((s.hour, truth, preds, m))
        if (i + 1) % 24 == 0 or i + 1 == len(samples):
            print(f"  {i + 1}/{len(samples)} maps, {time.time() - t0:.0f} s", flush=True)

    for tile, rows in sorted(panels.items()):
        path = Path(a.png_dir) / f"tmrt_{tile}_{png_day}.png"
        figure(sorted(rows, key=lambda x: x[0]), [r.label for r in runs], tile, png_day, path)
        print(f"[png] {path}", flush=True)

    print(f"\n[check] MAE over the exported {a.cell} maps vs the MAE the training job reported:", flush=True)
    for r in runs:
        tot, n = abs_err[r.label]
        rep = r.reported_mae.get(a.cell)
        subset = a.limit or a.no_tif
        rep_s = "n/a (subset)" if subset else f"{rep:.3f}" if rep is not None else "n/a"
        print(f"  {r.label:16s} exported {tot / max(n, 1):.3f} °C   reported {rep_s}", flush=True)
    if not a.no_tif:
        print(f"[done] GeoTIFFs under {a.out}; truth under {a.root}", flush=True)


if __name__ == "__main__":
    main()
