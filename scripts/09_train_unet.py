"""Train one U-Net (Schrodi baseline or ours) and evaluate it on the held-out cells.

Runs without solweig: pass --weather with a table that already has sun_alt/sun_az (Delhi: the exported *_sun.csv;
Freiburg: data/processed/freiburg_forcing.csv). The domain comes from PHYSIHEAT_DOMAIN (delhi | freiburg).

  Smoke (one-batch overfit):  python scripts/09_train_unet.py --model physiheat --limit 8 --epochs 5 --cells val
  Real run:                   python scripts/09_train_unet.py --model physiheat --target tmrt --epochs 30
  Config 0 on Freiburg:       PHYSIHEAT_DOMAIN=freiburg python scripts/09_train_unet.py --model schrodi --patch 256 \
                                  --batch-size 32 --outdir ...

--model schrodi is the line-for-line port of Schrodi et al.'s ConvEncoderDecoder (models/schrodi_network.py) with
their optimiser (Adam 1e-3, ExponentialLR 0.9999 per step), raw weather at the bottleneck and their 16 channels.
--model schrodi_simple is the earlier simplified U-Net (kept for the Delhi runs already made with it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.data import dataset as D
from physiheat.evaluation import metrics as M
from physiheat.models import physics_prior
from physiheat.models import schrodi_network as SN
from physiheat.models.physiheat_unet import PhysiHeatUNet, composite_loss, masked_l1
from physiheat.models.schrodi_unet import SchrodiUNet
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import STATIC, STATIC_ALL

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["schrodi", "schrodi_simple", "physiheat"], default="physiheat")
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
ap.add_argument("--base", type=int, default=32, help="width of our U-Net / schrodi_simple")
ap.add_argument("--dimension", type=int, default=64, help="width of the Schrodi network (their default 64)")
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
ap.add_argument("--no-landcover", action="store_true", help="Freiburg: drop our land-cover one-hot channels")
ap.add_argument("--attention", action="store_true", help="C1+: CBAM on every block + attention gates on skips")
ap.add_argument("--coordconv", action="store_true", help="C1+: append x/y coordinate channels")
ap.add_argument("--weather-bottleneck", action="store_true", help="C1: weather added once at the bottleneck")
ap.add_argument("--transformer", type=int, default=0, help="C3+: self-attention layers at the bottleneck")
ap.add_argument("--loss", choices=["l1", "composite"], default="l1", help="C4: Huber + shadow-edge gradient + tail")
ap.add_argument("--config", choices=["C0", "C1", "C2", "C3", "C4"],
                help="preset from configs/model_ladder.yaml; later command-line flags still apply")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--dry-run", action="store_true",
                help="build data + model, run ONE forward/backward on one batch (no weight update), then exit")


def apply_preset(argv):
    """--config Cn: fill the flags from configs/model_ladder.yaml, then re-parse so explicit flags win."""
    import yaml
    pre, _ = ap.parse_known_args(argv)
    if not pre.config:
        return ap.parse_args(argv)
    p = yaml.safe_load((config.ROOT / "configs" / "model_ladder.yaml").read_text())[pre.config]["args"]
    flags = ["--model", p["model"]]
    for k in ("patch", "batch_size", "dimension", "lr", "transformer"):
        if k in p:
            flags += [f"--{k.replace('_', '-')}", str(p[k])]
    if "loss" in p:
        flags += ["--loss", p["loss"]]
    for k, on_flag, off_flag in (("attention", "--attention", None), ("coordconv", "--coordconv", None),
                                 ("weather_bottleneck", "--weather-bottleneck", None),
                                 ("film", None, "--no-film"), ("shadow", None, "--no-shadow"),
                                 ("residual", None, "--no-residual"), ("landcover", None, "--no-landcover")):
        if k in p:
            if p[k] and on_flag:
                flags.append(on_flag)
            if not p[k] and off_flag:
                flags.append(off_flag)
    return ap.parse_args(flags + list(argv))


def main():
    a = apply_preset(sys.argv[1:])
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    mps = getattr(torch.backends, "mps", None)          # absent in torch < 1.12 (cluster builds can be older)
    dev = "cuda" if torch.cuda.is_available() else "mps" if (mps and mps.is_available()) else "cpu"


    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()


    print(f"[setup] domain {config.DOMAIN}, device {dev}, model {a.model}, target {a.target}, seed {a.seed}", flush=True)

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
    CH = {k: i for i, k in enumerate(STATIC_ALL)}
    BLDG_I = CH["bldg_h"]
    # Land cover (Freiburg only): SOLWEIG labels there use UMEP land cover (asphalt vs grass changes ground albedo,
    # emissivity and surface temperature), so our model gets one-hot channels for the non-building classes.
    LC_CODES = [1, 5, 6, 7] if ("land_cover" in CH and not a.no_landcover) else []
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
    t_stats = tuple(norm.s[a.target])          # label mean/std from training data, used to de-standardise Config 0

    shadow_ch = 0 if a.no_shadow else 1
    HOT = {"tmrt": [60.0], "utci": [32.0, 38.0]}[a.target]      # heat-tail thresholds on the TRUE label (deg C)
    sched = None
    if a.model == "schrodi":
        model = SN.ConvEncoderDecoder(input_channels=16, global_channels=9, dimension=a.dimension)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9999)      # stepped every iteration, as theirs
    elif a.model == "schrodi_simple":
        model = SchrodiUNet(spatial=16, temporal=9, base=a.base)
    else:
        model = PhysiHeatUNet(spatial=len(STATIC) + len(LC_CODES) + shadow_ch, temporal=9, base=a.base,
                              film=not a.no_film, residual=prior_c is not None,
                              k_sun=(prior_c or {}).get("k_sun", 15.0), k_shade=(prior_c or {}).get("k_shade", 0.0),
                              weather_mean=w_mean, weather_std=w_std, attention=a.attention, coordconv=a.coordconv,
                              transformer=a.transformer, weather_bottleneck=a.weather_bottleneck)
    model.to(dev)
    if a.model != "schrodi":
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {a.model}: {n_params / 1e6:.2f} M parameters"
          + (f", land-cover channels {LC_CODES}" if a.model == "physiheat" and LC_CODES else ""), flush=True)
    best, last = outdir / "best.pt", outdir / "last.pt"
    start_epoch, best_val = 0, float("inf")
    have_ckpt = False                     # True once best.pt belongs to THIS run (saved now, or loaded via --resume)
    if a.resume and last.exists():
        # full state after the last finished epoch: weights, optimiser moments, LR schedule, epoch, best val so far
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        start_epoch, best_val = ck["epoch"], ck["best_val"]
        have_ckpt = best.exists()
        print(f"[resume] {last}: continuing after epoch {start_epoch} (best val MAE so far {best_val:.3f})", flush=True)
    elif a.resume:
        print(f"[resume] no {last} in {outdir}: starting from scratch", flush=True)


    def to_batch(b):
        raw = b["static"].float().to(dev)
        st = (raw - torch.as_tensor(s_mean, device=dev)[:, None, None]) / torch.as_tensor(s_std, device=dev)[:, None, None]
        sh = b["shadow"].float().to(dev)
        w = b["weather"].float().to(dev)
        y = b[a.target].float().to(dev)
        m = b["mask"].float().to(dev)
        return raw, st, sh, w, y, m


    def schrodi_spatial(raw, st):
        """Their 16 channels, their normalisation (DEM/DSM/vegetation/walls standardised, land cover + SVFs raw).
        Delhi has no DEM or land-cover map: flat ground (DEM 0) and derived land cover (2 = building, else 1)."""
        out = []
        for name in SN.SPATIAL_NAMES:
            if name == "dem" and "dem" not in CH:
                out.append(torch.zeros_like(raw[:, :1]))
            elif name == "dsm" and "dsm" not in CH:
                out.append(st[:, BLDG_I:BLDG_I + 1])                    # Delhi: DSM = building height
            elif name == "land_cover" and "land_cover" not in CH:
                out.append((raw[:, BLDG_I:BLDG_I + 1] > 0).float() + 1.0)
            else:
                src = st if name in SN.STANDARDISED else raw
                out.append(src[:, CH[name]:CH[name] + 1])
        return torch.cat(out, 1)


    def ours_spatial(raw, st, sh):
        parts = [st[:, :len(STATIC)]]
        if LC_CODES:
            lc = raw[:, CH["land_cover"]]
            parts.append(torch.stack([(lc == c).float() for c in LC_CODES], 1))
        if shadow_ch:
            parts.append(sh)
        return torch.cat(parts, 1)


    def forward(raw, st, sh, w):
        if a.model == "schrodi":
            return model(schrodi_spatial(raw, st), SN.temporal_from_ours(w), statistics=t_stats)
        if a.model == "schrodi_simple":
            return model(schrodi_spatial(raw, st), (w - w_mean_t) / w_std_t)
        return model(ours_spatial(raw, st, sh), w, sh)


    @torch.no_grad()
    def evaluate(samples, patch=None, per_sample=1, batch=8):
        model.eval()
        ds = D.PatchDataset(samples, table, a.root, patch=patch, per_sample=per_sample, seed=7)
        load = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=a.num_workers)
        acc = M.Accumulator()
        for b in load:
            raw, st, sh, w, y, m = to_batch(b)
            pred = forward(raw, st, sh, w)
            acc.update(pred.cpu().numpy(), y.cpu().numpy(), m.bool().cpu().numpy())
        return acc.result()


    train_ds = D.PatchDataset(train, table, a.root, patch=a.patch, per_sample=a.per_sample, seed=a.seed)
    if a.dry_run:
        b = next(iter(DataLoader(train_ds, batch_size=min(a.batch_size, len(train_ds)), shuffle=False)))
        raw, st, sh, w, y, m = to_batch(b)
        model.train()
        pred = forward(raw, st, sh, w)
        loss = (composite_loss(pred, y, m, sh, hot=HOT[0]) if a.loss == "composite" else masked_l1(pred, y, m))
        loss.backward()
        grads = sum(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        print(f"[dry-run] input {tuple(raw.shape)} -> pred {tuple(pred.shape)}, loss {loss.item():.3f}, "
              f"finite grads on {grads}/{sum(1 for _ in model.parameters())} tensors; no weights updated", flush=True)
        sys.exit(0)
    for epoch in range(start_epoch, a.epochs):
        model.train()
        train_ds.set_epoch(epoch)
        load = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                          persistent_workers=False)
        t0, total, n = time.time(), 0.0, 0
        for b in load:
            raw, st, sh, w, y, m = to_batch(b)
            pred = forward(raw, st, sh, w)
            loss = (composite_loss(pred, y, m, sh, hot=HOT[0]) if a.loss == "composite" else masked_l1(pred, y, m))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total += loss.detach().item() * len(y)
            n += len(y)
        vr = evaluate(val, patch=min(256, a.patch * 2), per_sample=1, batch=max(1, a.batch_size // 2))
        print(f"[epoch {epoch + 1:3d}] loss {total / n:.3f}  val MAE {vr['mae']:.3f}  {time.time() - t0:.0f} s", flush=True)
        if vr["mae"] is not None and vr["mae"] < best_val:
            best_val = vr["mae"]
            torch.save({"model": model.state_dict(), "val_mae": best_val, "epoch": epoch + 1, "args": vars(a),
                        "domain": config.DOMAIN, "prior": prior_c, "lc_codes": LC_CODES,
                        "weather_mean": w_mean.tolist(), "weather_std": w_std.tolist()}, best)
            have_ckpt = True
            print(f"  saved {best} (val MAE {best_val:.3f})", flush=True)
        # written after best.pt, so a job killed at the wall time resumes from a consistent pair
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None,
                    "epoch": epoch + 1, "best_val": best_val}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)

    if not have_ckpt:                           # nothing saved this run: never fall back to a stale best.pt on disk
        torch.save({"model": model.state_dict(), "val_mae": best_val, "epoch": a.epochs, "args": vars(a),
                    "domain": config.DOMAIN, "prior": prior_c, "lc_codes": LC_CODES,
                    "weather_mean": w_mean.tolist(), "weather_std": w_std.tolist()}, best)
    ck = torch.load(best, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()

    # ---- final evaluation on whole tiles -------------------------------------------------------------------------
    report = {"model": a.model, "config": a.config, "domain": config.DOMAIN, "target": a.target, "args": vars(a), "prior": prior_c,
              "n_params": n_params, "best_epoch": ck.get("epoch"), "val_mae": best_val,
              "train": {"tiles": len({s.tile for s in train}), "days": len({s.day for s in train})}, "eval": {}}
    for cell in a.cells:
        samples, _ = D.build_index(cell, splits, a.root, scenarios=EVAL_SCENARIOS)
        if not samples:
            print(f"[eval] {cell}: no complete tile-days", flush=True)
            continue
        ds = D.PatchDataset(samples, table, a.root)
        acc = {k: M.Accumulator() for k in ["all", "sunlit", "shaded", "excluding_capped"] + [f"true_ge_{t:g}" for t in HOT]}
        by_hour, resized, times = {}, M.Accumulator(), []
        for i in range(len(ds)):
            b = {k: torch.as_tensor(v)[None] if isinstance(v, np.ndarray) else [v] for k, v in ds[i].items()}
            raw, st, sh, w, y, m = to_batch(b)
            with torch.no_grad():
                sync()
                t0 = time.perf_counter()
                pred = forward(raw, st, sh, w)
                sync()
                times.append(time.perf_counter() - t0)
                # Schrodi et al.'s test protocol: inputs, label and mask resized to 256 x 256 (nearest), masked L1
                r = lambda x: F.interpolate(x, size=(256, 256))
                pred_r = forward(r(raw), r(st), r(sh), w)
            mask = m[0, 0].bool().cpu().numpy()
            p, yt, shd = pred[0, 0].float().cpu().numpy(), y[0, 0].float().cpu().numpy(), sh[0, 0].cpu().numpy()
            sun, shade = M.sunlit_shade_masks(shd)
            acc["all"].update(p, yt, mask)
            acc["sunlit"].update(p, yt, mask & sun)
            acc["shaded"].update(p, yt, mask & shade)
            for t in HOT:
                acc[f"true_ge_{t:g}"].update(p, yt, mask & (yt >= t))
            if a.target == "tmrt":
                acc["excluding_capped"].update(p, yt, mask & M.tmrt_cap_mask(yt))
            by_hour.setdefault(str(samples[i].hour), M.Accumulator()).update(p, yt, mask)
            resized.update(pred_r[0, 0].cpu().numpy(), r(y)[0, 0].cpu().numpy(), r(m)[0, 0].bool().cpu().numpy())
        report["eval"][cell] = {"n_maps": len(samples), **{k: v.result() for k, v in acc.items()},
                                "schrodi_protocol_256px": resized.result(),
                                "by_hour": {k: v.result() for k, v in sorted(by_hour.items(), key=lambda kv: int(kv[0]))},
                                "inference_ms_per_tile": 1000 * float(np.median(times[1:] or times))}
        e = report["eval"][cell]
        print(f"[eval] {cell:10s} n={len(samples):4d} MAE {e['all']['mae']:.2f} RMSE {e['all']['rmse']:.2f} "
              f"bias {e['all']['bias']:+.2f} R2 {e['all']['r2']:.3f} | 256px-protocol L1 {e['schrodi_protocol_256px']['mae']:.2f} "
              f"| {e['inference_ms_per_tile']:.0f} ms/tile", flush=True)
    tag = f"{a.config or a.model}_{a.target}" + (f"_seed{a.seed}" if a.seed else "")
    (outdir / f"metrics_{tag}.json").write_text(json.dumps(report, indent=1))
    print(f"[done] {outdir}", flush=True)


if __name__ == "__main__":   # DataLoader workers re-import this file on macOS (spawn)
    main()
