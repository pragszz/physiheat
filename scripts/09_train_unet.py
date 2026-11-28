"""Train one U-Net (Schrodi baseline or ours) and evaluate it on the held-out cells.

Runs without solweig: pass --weather with the exported *_sun.csv. On the HPC, load the torch module and use the
24 GB RTX slice; see scripts/cluster/.

  Smoke (one-batch overfit):  python scripts/09_train_unet.py --model physiheat --limit 8 --epochs 5 --cells val
  Real run:                   python scripts/09_train_unet.py --model physiheat --target tmrt --epochs 30
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.data import dataset as D
from physiheat.evaluation import metrics as M
from physiheat.models import physics_prior
from physiheat.models.physiheat_unet import PhysiHeatUNet, masked_l1
from physiheat.models.schrodi_unet import SchrodiUNet
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import STATIC

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["schrodi", "physiheat"], default="physiheat")
ap.add_argument("--target", choices=["tmrt", "utci"], default="tmrt")
ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
ap.add_argument("--weather", default=str(config.WEATHER_CSV))
ap.add_argument("--outdir", required=True)
ap.add_argument("--cells", nargs="+", default=["test", "test_space", "test_time"], choices=list(config.CELLS))
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--per-sample", type=int, default=1, help="patches drawn per map per epoch (each re-reads labels)")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--base", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--num-workers", type=int, default=0)
ap.add_argument("--limit", type=int, help="use only the first N training/validation samples (smoke/overfit)")
ap.add_argument("--train-scenarios", nargs="+", default=["baseline"],
                help="scenario folders to train on; 'all' adds every tree variant on disk (augmentation). "
                     "Evaluation always uses baseline only, so the comparison table is not mixed with scenarios.")
ap.add_argument("--no-shadow", action="store_true",
                help="no shadow at all: drops the shadow channel AND the shadow-based residual prior")
ap.add_argument("--no-film", action="store_true")
ap.add_argument("--no-residual", action="store_true")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
outdir = Path(a.outdir)
outdir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[setup] device {dev}, model {a.model}, target {a.target}", flush=True)

splits, table = config.load_splits(), wx.load_weather(a.weather)
EVAL_SCENARIOS = ["baseline"]          # tree variants are scored separately (Phase 5 delta evaluation)
train_sc = None if "all" in a.train_scenarios else a.train_scenarios
train, missing = D.build_index("train", splits, a.root, scenarios=train_sc)
val, _ = D.build_index("val", splits, a.root, scenarios=EVAL_SCENARIOS)
if not train or not val:
    sys.exit("need complete training and validation tile-days")
if a.limit:
    train, val = train[:a.limit], val[:max(1, a.limit // 4)]
print(f"[data] {len(train)} train / {len(val)} val maps"
      + (f" ({len(missing)} train tile-days still missing)" if missing else ""), flush=True)

norm = D.Normaliser.fit(train, table, splits, a.root)
norm.save(outdir / "norm.json")
s_mean, s_std = np.array(norm.s["static"], np.float32).T
w_mean, w_std = np.array(norm.s["weather"], np.float32).T
BLDG_I = STATIC.index("bldg_h")
# The prior is built from the shadow map, so --no-shadow must drop it too; otherwise the "no shadow" ablation
# still sees shadow through the prior.
use_prior = a.model == "physiheat" and not a.no_residual and not a.no_shadow
if a.model == "physiheat" and a.no_shadow and not a.no_residual:
    print("[ablation] --no-shadow also disables the residual prior (it is computed from the shadow map)", flush=True)
prior_c = physics_prior.coefficients(train, table, a.root, a.target) if use_prior else None
if prior_c:
    print(f"[prior] {prior_c}", flush=True)
w_mean_t = torch.as_tensor(w_mean, device=dev)
w_std_t = torch.as_tensor(w_std, device=dev)

shadow_ch = 0 if a.no_shadow else 1
if a.model == "schrodi":
    model = SchrodiUNet(spatial=16, temporal=9, base=a.base)
else:
    model = PhysiHeatUNet(spatial=len(STATIC) + shadow_ch, temporal=9, base=a.base, film=not a.no_film,
                          residual=prior_c is not None,
                          k_sun=(prior_c or {}).get("k_sun", 15.0), k_shade=(prior_c or {}).get("k_shade", 0.0),
                          weather_mean=w_mean, weather_std=w_std)
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
best = outdir / "best.pt"
start_epoch, best_val = 0, float("inf")
have_ckpt = False                     # True once best.pt belongs to THIS run (saved now, or loaded via --resume)
if a.resume and best.exists():
    have_ckpt = True
    ck = torch.load(best, map_location=dev)
    model.load_state_dict(ck["model"])
    best_val = ck.get("val_mae", best_val)
    print(f"[resume] {best} (val MAE {best_val:.2f})", flush=True)


def to_batch(b):
    raw = b["static"].float().to(dev)
    st = (raw - torch.as_tensor(s_mean, device=dev)[:, None, None]) / torch.as_tensor(s_std, device=dev)[:, None, None]
    sh = b["shadow"].float().to(dev)
    w = b["weather"].float().to(dev)
    y = b[a.target].float().to(dev)
    m = b["mask"].float().to(dev)
    return st, sh, w, y, m, raw[:, BLDG_I:BLDG_I + 1] > 0


def schrodi_stack_t(st, bld):
    """(B,14,H,W) standardized STATIC + building mask -> (B,16,H,W) in the paper's channel order."""
    i = {k: n for n, k in enumerate(STATIC)}
    dem = torch.zeros_like(st[:, :1])
    lc = bld.float() + 1.0                       # derived land cover: building = 2, else paved = 1
    return torch.cat([dem, st[:, i["bldg_h"]:i["bldg_h"] + 1], st[:, i["canopy_h"]:i["canopy_h"] + 1], lc,
                      st[:, i["wall_h"]:i["wall_h"] + 1], st[:, i["wall_aspect"]:i["wall_aspect"] + 1], st[:, 4:]], 1)


def forward(st, sh, w, bld):
    if a.model == "schrodi":
        # standardise weather with training stats, as PhysiHeatUNet does inside FiLM; raw units (pressure ~975 hPa,
        # radiation ~900 W/m2) broadcast next to standardised maps would handicap the baseline
        return model(schrodi_stack_t(st, bld), (w - w_mean_t) / w_std_t)
    return model(torch.cat([st, sh], 1) if shadow_ch else st, w, sh)


@torch.no_grad()
def evaluate(samples, patch=None, per_sample=1, batch=8):
    model.eval()
    ds = D.PatchDataset(samples, table, a.root, patch=patch, per_sample=per_sample, seed=7)
    load = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=a.num_workers)
    acc = M.Accumulator()
    for b in load:
        st, sh, w, y, m, bld = to_batch(b)
        pred = forward(st, sh, w, bld)
        mb = m.bool()
        acc.update(pred.cpu().numpy(), y.cpu().numpy(), mb.cpu().numpy())
    return acc.result()


train_ds = D.PatchDataset(train, table, a.root, patch=a.patch, per_sample=a.per_sample, seed=a.seed)
for epoch in range(start_epoch, a.epochs):
    model.train()
    train_ds.set_epoch(epoch)
    load = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers)
    t0, total, n = time.time(), 0.0, 0
    for b in load:
        st, sh, w, y, m, bld = to_batch(b)
        loss = masked_l1(forward(st, sh, w, bld), y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.detach().item() * len(b)
        n += len(b)
    vr = evaluate(val, patch=min(256, a.patch * 2), per_sample=1, batch=max(1, a.batch_size // 2))
    print(f"[epoch {epoch + 1:3d}] loss {total / n:.3f}  val MAE {vr['mae']:.3f}  {time.time() - t0:.0f} s", flush=True)
    if vr["mae"] is not None and vr["mae"] < best_val:
        best_val = vr["mae"]
        torch.save({"model": model.state_dict(), "val_mae": best_val, "args": vars(a),
                    "prior": prior_c, "weather_mean": w_mean.tolist(), "weather_std": w_std.tolist()}, best)
        have_ckpt = True
        print(f"  saved {best} (val MAE {best_val:.3f})", flush=True)

if not have_ckpt:                           # nothing saved this run: never fall back to a stale best.pt on disk
    torch.save({"model": model.state_dict(), "val_mae": best_val, "args": vars(a), "prior": prior_c,
                "weather_mean": w_mean.tolist(), "weather_std": w_std.tolist()}, best)
ck = torch.load(best, map_location=dev)
model.load_state_dict(ck["model"])
model.eval()
report = {"model": a.model, "target": a.target, "args": vars(a), "prior": prior_c,
          "train": {"tiles": len({s.tile for s in train}), "days": len({s.day for s in train})}, "eval": {}}
for cell in a.cells:
    samples, _ = D.build_index(cell, splits, a.root, scenarios=EVAL_SCENARIOS)
    if not samples:
        print(f"[eval] {cell}: no complete tile-days", flush=True)
        continue
    ds = D.PatchDataset(samples, table, a.root)
    acc, cap = {}, M.Accumulator()
    for i in range(len(ds)):
        b = {k: torch.as_tensor(v)[None] if isinstance(v, np.ndarray) else [v] for k, v in ds[i].items()}
        st, sh, w, y, m, bld = to_batch(b)
        with torch.no_grad():
            pred = forward(st, sh, w, bld)
        mask = m[0, 0].bool().cpu().numpy()
        p, yt = pred[0, 0].float().cpu().numpy(), y[0, 0].float().cpu().numpy()
        h = samples[i].hour
        acc.setdefault(str(h), M.Accumulator()).update(p, yt, mask)
        acc.setdefault("all", M.Accumulator()).update(p, yt, mask)
        if a.target == "tmrt":
            cap.update(p, yt, mask & M.tmrt_cap_mask(yt))
    report["eval"][cell] = {"n_maps": len(samples), "all": acc["all"].result(),
                            "by_hour": {k: v.result() for k, v in sorted(acc.items()) if k.isdigit()},
                            **({"excluding_capped": cap.result()} if a.target == "tmrt" else {})}
    print(f"[eval] {cell:10s} n={len(samples):4d} MAE {report['eval'][cell]['all']['mae']:.2f}", flush=True)
(outdir / f"metrics_{a.model}_{a.target}.json").write_text(json.dumps(report, indent=1))
print(f"[done] {outdir}", flush=True)
