# PhysiHeat data dictionary

Values below were read from the downloaded files on 22 Nov 2026 (AGENTS.md §10: never guess names or units).

## ERA5 hourly single levels (`data/raw/era5_delhi_2024_{04,05,06}.nc`)

Downloaded with `scripts/03_era5_weather.py`; area N 28.75, W 77.0, S 28.50, E 77.375.
The CDS returns each "`.nc`" as a **zip** of two NetCDFs (instantaneous and accumulated variables);
`open_era5()` merges them. Coordinates: `valid_time` (UTC), `latitude`, `longitude`, `number`, `expver`.

| Variable | Units (file attrs) | long_name |
|---|---|---|
| `t2m` | K | 2 metre temperature |
| `d2m` | K | 2 metre dewpoint temperature |
| `u10` | m s**-1 | 10 metre U wind component |
| `v10` | m s**-1 | 10 metre V wind component |
| `sp` | Pa | Surface pressure |
| `ssrd` | J m**-2 | Surface short-wave (solar) radiation downwards (accumulated over the hour ending at `valid_time`) |
| `tp` | m | Total precipitation (accumulated over the hour ending at `valid_time`) |

## Weather table (`data/processed/era5_delhi_2024_amj.csv`)

Point nearest 28.61 N, 77.21 E. 2160 rows = 90 whole days, 2024-04-02 to 2024-06-30 (partial edge days dropped). No NaNs.

| Column | Units | Derivation | Range in file |
|---|---|---|---|
| `time_ist` | IST, whole hours | `valid_time` + 5 h (middle of the radiation hour in IST) | |
| `ta` | °C | t2m − 273.15 | 18.5 – 46.5 |
| `rh` | % | Magnus formula from t2m, d2m, clipped 0–100 | 10.1 – 98.9 |
| `ws` | m/s | hypot(u10, v10) | 0.2 – 8.4 |
| `wd` | degrees, direction wind blows FROM, clockwise from N | atan2(−u10, −v10) | 0 – 360 |
| `global_rad` | W/m² | ssrd / 3600, clipped ≥ 0 | 0 – 1021 |
| `rain` | mm/h | tp × 1000, clipped ≥ 0 | 0 – 7.1 |
| `pressure` | hPa | sp / 100 | 965.7 – 988.4 |

Hottest days (daily max `ta`): 2024-05-28 (46.5 °C), 05-29, 05-31, 05-30, 06-17.

## HiTIC-India (`data/raw/hitic_india/HI_monthly_mean_2003_2020.nc`, 2.10 GB)

Zenodo record 18510627 (concept 18510626), CC-BY-4.0. Size and MD5 (`3d882cc6bd9562afe0ba62992557263c`) match Zenodo.
Delhi crop: `HI_monthly_mean_2003_2020_delhi.nc` (1.9 MB, lat 28.40–28.90, lon 76.83–77.35), made by `scripts/01`.

| Item | Value |
|---|---|
| Variable | `HI` (time, latitude, longitude), float32, **no attributes: units not stated** |
| Coordinates | `time` (216 monthly steps, 2003-01-01 … 2020-12-01, first of month), `latitude` 7.60–37.10, `longitude` 68.00–97.25 (~0.009° ≈ 1 km) |
| Global attrs | `description`: "Monthly mean HI merged for 2003–2020"; `note`: "Each time slice is monthly mean for that year-month." |
| Delhi values | 13.0 – 33.3; box mean by month Jan 15.4 … May 29.9, Jun 30.4, Dec 16.9. No NaNs. |
| **Units (inferred)** | **°C**: the seasonal cycle and magnitudes fit a daily-mean (day + night) heat index in °C, not °F or K. Not confirmed by the file; check the ESSD paper before quoting numbers. |

Map: `outputs/figures/hitic_mayjun_tiles.png` (May–Jun mean 2003–2020, tiles overlaid). The hottest 1 km cells are in
the west and north-west of the box (probably rural / bare ground: assumed, not checked); the dense central and south Delhi core is among the cooler parts
(daily-mean index at 1 km, ERA5-based: it reflects land cover, not street-level shade). The first 20 tiles sat at
the 3rd–58th percentile of the Delhi box, so 4 built-up tiles from the hotter west/north were added (Najafgarh p71,
Mundka p75, Paschim Vihar p55, Netaji Subhash Place p51). The 24 tiles now span the 3rd–75th percentile (median 22).
Only Najafgarh and Mundka are in the hottest third. No tile is above p75; that those cells are farmland was assumed, not checked.
Report framing: tiles cover four neighbourhood types and span the city's HiTIC heat range; HiTIC is context only.

## Tile rasters (`data/raw/tiles/<tile>_{dsm,cdsm}.tif`)

Exported with `scripts/02_gee_export_tile.py`, 24 tiles listed in `configs/tiles.yaml`.
All: float32, 500 × 500 px, 2 m pixels, EPSG:32643, upper-left corner snapped to the 2 m grid, nodata unset (no gaps).
DSM and CDSM of each tile have identical transforms (asserted).

| File | Source | Content |
|---|---|---|
| `_dsm` | `GOOGLE/Research/open-buildings-temporal/v1`, 2023, band `building_height` | Building height above ground (m) where `building_presence` > 0.5, else 0. Max seen 97.3 m (Gurgaon), 95.8 m (Connaught Place). |
| `_cdsm` | `projects/meta-forest-monitoring-okw37/assets/CanopyHeight`, band 0 (its only band, named `cover_code`, although it holds height in m) | Canopy height above ground (m), **whole metres**; set to 0 on building pixels. Max seen 33 m. |

Terrain check (22 Nov 2026): relief (p95 − p5) of Copernicus GLO-30 within each tile is < 17 m for every tile
scored. GLO-30 is a surface model, so this includes rooftops. It suggests flat ground but does not prove it: the 20–40 m Ridge
figure used earlier was from memory. Pragya still to confirm `shahpur_jat` and `hauz_rani` are not Ridge.
Per-tile building / tree shares and relief are noted in `configs/tiles.yaml`.

Resolved:
- **`building_presence` threshold:** kept 0.5 (Pragya, 23 Nov; reason in `configs/preprocess.yaml`). Najafgarh was not among the 5 tiles checked.
- **Canopy haze: keep all canopy** (Neeti, 24 Nov; `canopy_min_height_m: null`). Canopy of 1–2 m covers 3.7–15.9 % of each tile.
  - *Visual check:* 48 random 2 m pixels, 2 per tile, labelled on satellite imagery: tree 25, roof 10, ground 6, bush 2, other 1, unsure 4.
    Trees = 25 of 44 sure points (57 %, 95 % CI 42–70 %; 62 % weighted by each tile's 2 m pixel count). The rule, set before labelling, was:
    half or more trees = keep all, fewer = 3 m cut-off, 40–60 % = too close to call, keep all.
    By type: planned_green 9/11, highrise 6/8, dense_lowrise 5/13, commercial 5/12 (small groups).
    Result code, in script order: `TBTRTUTRTGRRRRRTTTTTUTTTGTTORRTTTGGTGGRTBTTUUTTT`. Claude suggested labels for 4 points (2 of them tree); treating those 2 as unsure gives 23/42 (55 %).
  - *SOLWEIG, 17 June 2024 (training day), 3 tiles:* a 2 m cut-off changes mean Tmrt at 13:00 by 0.0 °C on the removed (1 m) pixels, so 1 m canopy is nearly inert.
    A 3 m cut-off warms the 2 m pixels by +4.4 to +5.1 °C at 13:00, and all open ground by +0.27 to +0.38 °C. In Dwarka Sector 12 it changed no
    pixel of the shadow map in any hour checked, so that cooling does not come through the shadow map (cause not confirmed).

Limitations for the report:
- About 43 % of sure 2 m points were not trees, so SOLWEIG probably makes a few percent of each tile about 5 °C too cool at midday there.
- 23 % of sure points were roofs (6 of 13 in dense low-rise): probably buildings missed by the building layer.
- Small sample, one labeller; canopy and imagery can be offset by a few metres. The 5 points with no canopy ≥ 3 m within about 4 m were all not trees,
  so removing only isolated low canopy could be tried later (too few points to decide now).

- **Ground type:** SOLWEIG runs use default ground everywhere, so grass, soil and paving are treated alike and parks may be too hot (size not tested).
  The Schrodi land-cover channel is derived (building = 2, else paved = 1; Neeti, 24 Nov, `configs/preprocess.yaml`) and is a network input only.
- **Tree phenology (SOLWEIG default):** trees are leafless before day 97 (~6 April), with canopy transmissivity 0.5, so on the 2024-04-02
  training day canopy casts only ~50 % shade (measured mean shadow ~0.5 under >= 5 m canopy vs ~0.1 from 7 April). One training day only;
  all val/test/scenario days are leaf-on. State this in the report and in the shade-check comment (`src/physiheat/physics/solweig_runner.py`).
- **Near-zenith noon shade is sub-pixel (Neeti, 27 Nov):** on 17 June 2024 the 12:00 sun is at 82.8 deg, so a low-rise tile's shadows fall
  within a 2 m pixel and SOLWEIG returns shadow ~1 everywhere (jahangirpuri open-ground mean 1.000, under-canopy 1.000; chandni_chowk, with
  taller buildings, 0.885). This is physical, not the `cdsm_relative=False` trap. The shade guard therefore samples **09:00** (sun ~50 deg):
  correct surface 0.11 under >= 5 m canopy, broken `cdsm_relative=False` 0.92, so the trap is still caught at the 0.75 threshold. Noon Tmrt/shadow
  labels are kept as SOLWEIG gives them.
