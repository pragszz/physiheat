# Pre-simulation checks: who does what

Four checks must be finished before Phase 2 (batch SOLWEIG runs) starts. Each has one owner and a
step-by-step guide. **Target: all done by Tuesday 24 Nov 2026, end of day**, so SOLWEIG runs can
start on 25 Nov.

| # | Task | Owner | Guide | Time | Decision is recorded in |
|---|---|---|---|---|---|
| 1 | Confirm the 24 tile centres on a map | **Pragya** | [pragya_tiles_and_buildings.md](pragya_tiles_and_buildings.md) (Part A) | ~1.5 h | `configs/tiles.yaml` (`verified: true`) |
| 2 | Check the building threshold against satellite imagery | **Pragya** | [pragya_tiles_and_buildings.md](pragya_tiles_and_buildings.md) (Part B) | ~1.5 h | `configs/preprocess.yaml` |
| 3 | Choose the canopy cut-off for the 1–2 m "haze" | **Neeti** | [neeti_canopy_cutoff.md](neeti_canopy_cutoff.md) | ~2 h | `configs/preprocess.yaml` |
| 4 | Pick the 20–30 simulation days and write the day split | **Soham** | [soham_simulation_days.md](soham_simulation_days.md) | ~1.5 h | `configs/splits.yaml` |

Why this split: Pragya knows Delhi best, and tasks 1 and 2 are judged by eye on satellite imagery
of Delhi neighbourhoods with the same map tool. Soham picks the days, which needs only the weather
table and a script. Neeti owns the dataset builder and models, where the canopy layer becomes a
model input. AGENTS.md §9 lists the same owners.

## How the tasks depend on each other

```
Task 1 (tile centres) ──► if a tile moves: re-export it ──┐
Task 2 (building threshold) ──► if it changes: re-export ALL tiles ──┼──► Phase 2: SOLWEIG batch (Pragya)
Task 3 (canopy cut-off) ──► applied when SOLWEIG inputs are built ──┤
Task 4 (days) ───────────────────────────────────────────────────────┘
```

All four can run **in parallel**. Only the re-export after tasks 1–2 has to wait for Pragya. Neeti
runs it, because the data and the Earth Engine key are on Neeti's laptop.

## What is where

- **Data is not in git** (`data/`, `outputs/` are ignored). It is on Neeti's laptop:
  24 tiles in `data/raw/tiles/`, the ERA5 table `data/processed/era5_delhi_2024_amj.csv`, HiTIC in
  `data/raw/hitic_india/`. Neeti shares individual files when a guide needs them.
- **Map files for reviewing tiles** are in git: `docs/prep/files/tiles.kml` and
  `docs/prep/files/ee_tile_review.js`. They are generated from `configs/tiles.yaml` by
  `python scripts/review/make_review_files.py`, so re-run that after any tile change.
- **Helper scripts** are in `scripts/review/`:
  `propose_days.py` (task 4), `canopy_haze.py` (task 3), `building_threshold_agreement.py` (task 2).
- **Background on every dataset** (variables, units, what was checked): `docs/data_dictionary.md`.

## Rules that apply to everyone

- **Never put a key, token or password** in a file in this folder, in git, or in a chat. The Earth
  Engine key lives only in `~/.config/physiheat/ee-key.json`; the Copernicus token only in `~/.cdsapirc`.
- **Record every decision with a date, your name and a one-line reason** in the config file named
  above, so the report can cite it.
- **Work on a branch** (`feature/prep-tiles` (Pragya), `feature/prep-canopy` (Neeti), `feature/prep-days` (Soham)) and open a
  small pull request. Don't commit data files.
- **If something looks wrong, write down exactly what you saw** (tile, coordinates, screenshot) in
  the PR or the team chat rather than working around it.

## Setting up the repo on your laptop (for Soham; Pragya only needs a browser)

Needs Python 3.11–3.13 and git. In PowerShell, from the folder where you keep projects:

```powershell
git clone <the team's GitHub URL for physiheat>
cd physiheat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-demo.txt
.venv\Scripts\python demo\smoke_test.py
```

The last line must end with `SMOKE TEST PASSED`. If it doesn't, post the full error in the team chat.
