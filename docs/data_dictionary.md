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

## Tile rasters (`data/raw/tiles/<tile>_{dsm,cdsm}.tif`)

Exported with `scripts/02_gee_export_tile.py`, 20 tiles listed in `configs/tiles.yaml`.
All: float32, 500 × 500 px, 2 m pixels, EPSG:32643, upper-left corner snapped to the 2 m grid, nodata unset (no gaps).
DSM and CDSM of each tile have identical transforms (asserted).

| File | Source | Content |
|---|---|---|
| `_dsm` | `GOOGLE/Research/open-buildings-temporal/v1`, 2023, band `building_height` | Building height above ground (m) where `building_presence` > 0.5, else 0. Max seen 97.3 m (Gurgaon), 95.8 m (Connaught Place). |
| `_cdsm` | `projects/meta-forest-monitoring-okw37/assets/CanopyHeight`, band 0 | Canopy height above ground (m), **whole metres**; set to 0 on building pixels. Max seen 33 m. |

Open questions for the team:
- **Canopy haze:** 4–14 % of each tile has canopy of 1–2 m (values > 0 and < 3 m), often smeared over roads. Likely shrubs or model blur rather than shade trees. Decide a cut-off (e.g. set < 3 m to 0) before running SOLWEIG, and apply it to every tile and tree variant.
- **`building_presence` threshold 0.5** not yet checked against imagery (AGENTS.md §8 trap 4).
