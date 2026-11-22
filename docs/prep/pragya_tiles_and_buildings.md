# Pragya: confirm tile centres (Part A) and check the building threshold (Part B)

**Time:** about 3 hours in total. **Needs:** a browser and a Google account. No Python.
**Deliver by:** Tuesday 24 Nov 2026, end of day, as one pull request on branch `feature/prep-tiles`.

---

## 0. One-time setup (15 min)

You will use the **Earth Engine Code Editor**, a web page that shows satellite imagery with our
data layers on top.

1. **Access to the Cloud project.** You created `physiheat`, so your Google account already has access.
   Use that same account below. (Anyone else doing this task needs the roles **Earth Engine Resource
   Viewer** and **Service Usage Consumer**, granted at console.cloud.google.com → IAM & Admin → IAM.)
2. **Open the Code Editor:** https://code.earthengine.google.com and sign in with that account.
   If it asks for a Cloud project, choose **physiheat**. (If you instead see "This app is blocked",
   stop and tell Neeti: you can do Part A with Google Earth instead, see A.5.)
3. **Load the review script.** Open `docs/prep/files/ee_tile_review.js` from the repo (on GitHub,
   click the file, then the "Raw" button), select all, copy. In the Code Editor click **New → File**,
   paste it into the middle panel, and press **Run**.
4. You should see satellite imagery of Delhi, **orange squares** (our 24 tiles), and a panel on the
   left with a **"Jump to tile..."** menu. The **Layers** menu (top-right of the map) turns layers on
   and off.

What the layers mean:

| Layer | Meaning |
|---|---|
| TILE edges (orange) | The exact 1 km × 1 km area we exported |
| BUILDINGS presence > 0.5 (yellow, current) | Pixels we currently treat as buildings |
| BUILDINGS presence > 0.3 (cyan) / > 0.7 (red) | The same at a looser / stricter threshold |
| reference: Open Buildings v3 footprints (white) | Building outlines from a *different* Google model, for comparison (not ground truth) |
| CANOPY ... | For Neeti's task; you can ignore these |

**Clicking anywhere on the map** shows the values at that point in the left panel:
building presence (0–1), building height (m) and canopy height (m).

---

## Part A: confirm the 24 tile centres (about 1.5 h, 3–4 min per tile)

Background: Claude proposed the tile locations. They were checked against data (building share,
flat ground, no overlaps), but **nobody has looked at them on a map yet**. Three were already moved
because they landed on a golf course and on empty land.

### A.1 For each tile (use "Jump to tile..." to go through the list)

Look at the satellite image inside the orange square and answer four questions:

1. **Is it the named place?** Zoom out one or two steps: is the square on the neighbourhood its name
   says (e.g. `connaught_place` should show the circular blocks)? Google Maps in another tab helps:
   search the name and compare.
2. **Is it the right type?**
   - `dense_lowrise`: tightly packed small roofs, narrow lanes, few trees
   - `planned_green`: regular blocks and streets, many street trees and parks
   - `commercial`: markets, malls, offices, wide roads
   - `highrise`: tall towers with long shadows, group-housing blocks
3. **Is it mostly built-up?** A tile that is more than about a third park, farmland, construction site,
   rail yard or water is a poor training example.
4. **Anything odd?** Large construction sites, an airport, a river, a hill.

### A.2 Record the result in `configs/tiles.yaml`

- **Looks right:** change `verified: false` to `verified: true` on that tile's line. At the end of the
  comment, add `| checked 23 Nov Pragya`.
- **Small problem but usable** (e.g. a big park in one corner): set `verified: true` and add the note
  to the comment.
- **Wrong place or wrong type:** keep `verified: false` and do A.3.

### A.3 Moving a tile

1. In Google Maps, right-click the new centre → the first menu line is `lat, lon`; click it to copy.
2. Rules for the new centre:
   - **at least 1.3 km from every other tile centre**, so tiles don't overlap;
   - **not on the Delhi Ridge** (the forested hills near JNU, Vasant Vihar, Mehrauli, Sanjay Van, the
     North Ridge by Delhi University), because our simulations assume flat ground;
   - same neighbourhood type as the tile it replaces.
3. Edit the tile's `lat`/`lon` in `configs/tiles.yaml` (4 decimals), keep `verified: false`, and add
   `| moved 23 Nov Pragya: <reason>` to the comment.
4. Tell Neeti the tile name. Neeti re-exports it and regenerates the review files. You then check it
   once more and set `verified: true`.

### A.4 Watch-list (look at these more carefully)

| Tile | Why |
|---|---|
| `new_friends_colony`, `model_town`, `dwarka_sec12` | Replacements chosen from OpenStreetMap; not yet seen on imagery |
| `najafgarh`, `mundka`, `paschim_vihar`, `netaji_subhash_place` | Added for the hot west/north; check they are built-up neighbourhoods |
| `netaji_subhash_place` | Has many open plots: is it really a "commercial" tile? |
| `gurgaon_cybercity` | Outside Delhi NCT (Haryana). Team decision: keep or replace with another high-rise tile? |
| `shahpur_jat`, `hauz_rani` | Forest along one edge: confirm it is a flat park, not Ridge |

### A.5 If the Code Editor is blocked: Google Earth

Open https://earth.google.com/web → **Projects → New project → Import KML file from computer** →
choose `docs/prep/files/tiles.kml` (download it from GitHub first). The tile squares appear, coloured
by type, and you can do A.1–A.3 the same way. You can't do Part B this way.

---

## Part B: check the building threshold (about 1.5 h)

Background: Open Buildings gives each pixel a **building_presence** score from 0 to 1. It is
uncalibrated, so we must choose the cut-off ourselves. Right now everything above **0.5** counts as
a building. Too low, and roads and courtyards become "buildings" that cast fake shade. Too high, and
real buildings disappear.

A first comparison with the separate v3 footprint dataset (`scripts/review/building_threshold_agreement.py`,
run 22 Nov) found:

| Threshold | % of tile called building | Precision vs v3 | Recall vs v3 | IoU |
|---|---|---|---|---|
| 0.3 | 36.7 | 0.51 | 0.82 | 0.457 |
| 0.4 | 33.0 | 0.53 | 0.77 | 0.458 |
| **0.5 (current)** | 28.6 | 0.56 | 0.70 | 0.450 |
| 0.6 | 23.2 | 0.59 | 0.61 | 0.426 |
| 0.7 | 16.2 | 0.63 | 0.47 | 0.367 |

So 0.6 and 0.7 lose too many buildings, and 0.3–0.5 are equally close to v3. **Your by-eye check
decides between 0.3, 0.4 and 0.5.** v3 is another model, not ground truth, so it can't decide this alone.

### B.1 Pick 5 test tiles

One of each type plus the hardest case:
`connaught_place`, `seelampur` (very dense), `paschim_vihar` (trees over roofs), `dwarka_sec12`
(towers), `mundka` (dense, informal).

### B.2 In each test tile, check 4 spots

Zoom to street level (scale bar about 50 m) at four spots spread over the tile: near each corner,
about halfway to the centre. At each spot:

1. Turn on only **presence > 0.5 (yellow)** and look at about 5 buildings you can clearly see in the
   imagery. For each, note whether it is:
   - **covered:** mostly yellow;
   - **missed:** mostly not yellow;
   - **merged:** yellow spreads across the lane into the next block.
2. Look at about 3 non-building places (road, courtyard, open plot, tree crown): is any of it
   yellow? Count each one as a **false building**.
3. Repeat steps 1–2 with **presence > 0.3 (cyan)**, then with **> 0.4**. The script doesn't show 0.4,
   so click a few pixels near edges and read the presence value in the left panel instead.

Record it in a small table (a copy is fine in the PR description):

| Tile | Spot | Threshold | Covered | Missed | Merged | False building |
|---|---|---|---|---|---|---|
| connaught_place | NE | 0.5 | 5 | 0 | 0 | 0 |
| ... | | | | | | |

The imagery and the building layer can be a few years apart, so ignore buildings that are clearly
newer or demolished.

### B.3 Decide

- Choose the threshold with the **fewest missed + false building** in total. If it's a tie, keep
  **0.5**, because it doesn't require re-exporting everything.
- **Fake shade is worse than a missed small shed.** If 0.3 or 0.4 fills lanes and courtyards in the
  dense tiles (`seelampur`, `mundka`), don't choose it.
- If one threshold works for planned areas but clearly fails in dense ones, write that down. It
  becomes a limitation in the report; we still use one threshold for all tiles.

### B.4 Record it

In `configs/preprocess.yaml`:

```yaml
building_presence_threshold: 0.5          # or 0.4 / 0.3
building_presence_decided: "2026-11-23, Pragya: <one-line reason, e.g. 0.4 recovered small roofs in Mundka without merging lanes>"
```

If the value changed from 0.5, tell Neeti, who re-exports all 24 tiles (about 4 min) and re-runs the
checks.

---

## Done when

- [ ] Every tile in `configs/tiles.yaml` has `verified: true`, or has been moved and re-checked
- [ ] Watch-list items answered (including the Gurgaon decision)
- [ ] `building_presence_threshold` and `building_presence_decided` filled in
- [ ] Counts table and 2–3 screenshots (one dense tile, one planned) attached to the PR
- [ ] PR opened from `feature/prep-tiles`, Neeti asked to review
