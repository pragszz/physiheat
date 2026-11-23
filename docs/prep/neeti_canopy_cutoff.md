# Neeti: choose the canopy cut-off for the 1–2 m "haze"

**Time:** about 2 hours. **Needs:** this laptop (it has the tiles, the ERA5 table, the Earth Engine
key and the `.venv`). **Deliver by:** Tuesday 24 Nov 2026, end of day, as a PR on `feature/prep-canopy`.

> **Decided 24 Nov 2026 (Neeti): keep all canopy** (`canopy_min_height_m: null`). Evidence and limitations are in
> `docs/data_dictionary.md`. Parts of this guide, written by Claude on 22 Nov, turned out wrong:
> - low canopy covers 3.7–15.9% of a tile (not 4–14%), and 48–85% of it is near a taller crown depending on the tile (not 70–80%);
> - "SOLWEIG treats every canopy pixel as a small tree that casts shade" is not supported: 1 m canopy is nearly inert, and removing
>   2 m canopy changed no shadow pixel in Dwarka Sector 12, although those pixels warm by about 5 °C at midday;
> - the +1.8 °C for Connaught Place averages in the inert 1 m pixels; on the 2 m pixels it is +4.7 °C;
> - the steps below mixed 1 m and 2 m pixels, and the decision rules in step 3 were replaced by the rule in the data dictionary.

## The question

The Meta/WRI canopy layer stores height in **whole metres**. In every tile, 4–14% of pixels have
canopy of only **1 or 2 m**, often smeared along roads. SOLWEIG treats every canopy pixel as a small
tree that casts shade. If those pixels are blur or noise, they add **fake shade** to our training
labels. If they are real (hedges, shrubs, the thin edges of tree crowns), removing them throws away
real shade.

The decision: **below what height do we set canopy to 0 before running SOLWEIG?** The options:

| Option | Rule | Effect |
|---|---|---|
| A | keep everything (`null`) | All canopy kept; risk of fake shade |
| B | cut-off 2 m | Removes only the 1 m pixels |
| C | cut-off 3 m | Removes 1 m and 2 m pixels |
| D | remove only *isolated* low canopy | Keeps 1–2 m pixels next to a ≥ 3 m crown (crown edges) and removes the rest. Needs a few lines of code in the SOLWEIG input builder. |

The cut-off is applied **when SOLWEIG inputs are built**, not at export. The raw canopy files stay
unchanged, so the decision can be revisited without re-downloading anything.

## What is already known (from `scripts/review/canopy_haze.py`, run 22 Nov)

Low canopy (1–2 m) as a share of each tile, split into **crown edge** (within 4 m of canopy ≥ 3 m)
and **isolated**:

| Type | Low canopy, crown edge | Low canopy, isolated |
|---|---|---|
| dense_lowrise | 2.0–8.5% | 0.8–5.8% (Najafgarh highest) |
| planned_green | 4.9–10.5% | 1.2–3.6% |
| commercial | 3.5–9.0% | 1.9–3.2% |
| highrise | 5.5–11.3% | 2.2–4.6% |

**Most of the "haze" (about 70–80%) is at crown edges**, not alone on roads. So a hard 3 m cut-off
mostly *shrinks real tree crowns* rather than removing noise. Full table:
`outputs/review/canopy_bands.csv`.

SOLWEIG test, Connaught Place, 17 June 2024 (a training day), 13:00, cut-off 3 m:
- canopy removed on 11.9% of the tile;
- Tmrt on those pixels rises by **+1.8 °C on average** (95th percentile +6.1 °C);
- averaged over all open ground the change is **+0.27 °C**.

Figure: `outputs/review/canopy_cutoff_connaught_place.png`.

So the choice matters locally: it is about the size of the errors we hope our model gets below. It
barely moves the tile average.

## Steps

### 1. Look at the haze on satellite imagery (40 min)

Open the Earth Engine Code Editor with `docs/prep/files/ee_tile_review.js` (setup in Pragya's guide,
section 0). For **`dwarka_sec12`** (most haze), **`najafgarh`** (most isolated haze) and
**`connaught_place`**:

1. Turn on **CANOPY haze: 1–2 m only (magenta)** and zoom to street level in 3 spots per tile.
2. For each magenta patch, decide what the imagery shows:
   - **crown edge:** the rim of a visible tree;
   - **small vegetation:** a hedge, shrub or young tree;
   - **nothing:** a bare road, roof edge or plot, so noise.
3. Switch between **"CANOPY kept if cut-off = 2 m"** and **"= 3 m"**: which one matches the tree
   crowns you can see?
4. Note rough counts (e.g. "Dwarka: 12 patches = 8 edge, 2 shrub, 2 nothing").

### 2. Run SOLWEIG with different cut-offs (30 min, mostly waiting)

Use a **training** day, never a test day: 2024-06-17 is hot, and 2024-06-27 is dull. In PowerShell,
from the repo folder:

```powershell
.venv\Scripts\python scripts\review\canopy_haze.py --solweig dwarka_sec12 2024-06-17 --cutoff 3
```

```powershell
.venv\Scripts\python scripts\review\canopy_haze.py --solweig najafgarh 2024-06-17 --cutoff 3
```

```powershell
.venv\Scripts\python scripts\review\canopy_haze.py --solweig dwarka_sec12 2024-06-17 --cutoff 2
```

Each run takes about a minute and prints the Tmrt change on the removed pixels and over open
ground. It also saves a map to `outputs/review/canopy_cutoff_<tile>.png`, which is overwritten by the
next run of the same tile, so open it before moving on. It also checks that trees still cast shade:
an error mentioning `cdsm_relative` means stop and investigate (AGENTS.md §8).

### 3. Decide (20 min)

- If step 1 shows magenta **mostly on bare ground**: choose **C (3 m)**. It removes noise and the
  shrunken crowns cost little.
- If magenta is **mostly crown edges or real shrubs**: choose **A (keep all)** or **D (isolated only)**.
  D is the most faithful, but needs code in the input builder.
- If it's mixed: **B (2 m)** is the compromise, removing only the least reliable 1 m values.
- Whatever you choose, apply it **identically** to the baseline canopy and to every tree-variant
  canopy. Otherwise the tree-scenario Δ includes the cut-off effect.

### 4. Record it

In `configs/preprocess.yaml`:

```yaml
canopy_min_height_m: 3        # or null (keep all) / 2; for option D use null and add the line below
# canopy_rule: isolated_only  # option D: drop 1-2 m pixels not within 4 m of canopy >= 3 m
canopy_min_height_decided: "2026-11-24, Neeti: <one-line reason with the numbers from steps 1-2>"
```

Add a short paragraph with the step 1 counts and the step 2 numbers to `docs/data_dictionary.md`
under "Open questions", and mark it resolved.

## Done when

- [ ] Step 1 counts noted for 3 tiles
- [ ] Step 2 run for at least 2 tiles, numbers noted
- [ ] `canopy_min_height_m` and `canopy_min_height_decided` filled in
- [ ] `docs/data_dictionary.md` updated
- [ ] PR opened from `feature/prep-canopy`, Pragya asked to review (the SOLWEIG batch uses it)
