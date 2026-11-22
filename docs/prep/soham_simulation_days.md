# Soham: pick the 20–30 simulation days and write the day split

**Time:** about 1.5 hours. **Needs:** the repo set up on your laptop (see README, "Setting up the
repo") plus the ERA5 table from Neeti. **Deliver by:** Tuesday 24 Nov 2026, end of day, as a PR on
`feature/prep-days`.

## The question

We have hourly weather for **90 whole days (2 April – 30 June 2024)**. SOLWEIG will simulate the
hours 07–18 IST of only **20–30 of them**, so the choice decides what weather the models learn
from. AGENTS.md §5 explains why this matters: each day gives only ~12 weather situations, so if the
training days all look alike, the model's weather input learns nothing but the time of day.

You decide four lists:

| List | Size | Purpose |
|---|---|---|
| `test` | 3 | The 3 hottest days: the headline "unseen hot day" result. Never used for training or tuning. |
| `val` | 3 | For choosing model settings (epochs, learning rate). Not used for training. |
| `train` | 20–24 | Everything the models learn from. Should cover hot/mild, clear/dull, dry/humid, and Apr→Jun. |
| `scenario` | 5 | Days that also get the ~10 tree-planting variants: the 3 test days + 2 train days. |

**Days next to a test day are left out entirely** (`buffer_excluded`). 28–31 May was one heatwave,
and neighbouring days have nearly identical weather, so training on 30 May and testing on 29 May
would be close to testing on training data.

## Steps

### 1. Get the weather table (5 min)

Neeti sends you `era5_delhi_2024_amj.csv` (177 KB). Put it in the repo at
`data\processed\era5_delhi_2024_amj.csv`. The `data` folder is not in git, so create it:

```powershell
New-Item -ItemType Directory -Force data\processed
```

Its columns are described in `docs/data_dictionary.md` (section "Weather table").

### 2. Generate the starting proposal (2 min)

```powershell
.venv\Scripts\python scripts\review\propose_days.py
```

This prints a proposed `days:` block and writes:
- `outputs/review/day_stats.csv`: one row per day with daily max temperature, daytime radiation,
  humidity, wind and rain, and the proposed role;
- `outputs/review/day_proposal.png`: left, every day as temperature vs radiation, coloured by role;
  right, the same days through the season.

How it chooses: test = the 3 hottest days (28, 29, 31 May); their neighbours (27, 30 May, 1 June)
are excluded; val = days near the 85th/50th/15th percentile of temperature; train = 22 days, each one
picked to be as **different as possible** from those already chosen (temperature, radiation,
humidity, date).

The proposal from 22 Nov covers 31.7–45.6 °C and 4 of the 5 dull days (daytime radiation below
5000 Wh/m²), with 7 April, 6 May and 9 June days. **It is a starting point, not the answer.**

### 3. Review it (45 min)

Open `day_proposal.png` and `day_stats.csv` (Excel is fine) and check:

1. **Coverage gaps.** On the left plot, is there a region of unused grey dots with no blue near it?
   The 22 Nov proposal has **no training days between 17 May and 7 June**, the run-up to the
   heatwave. Consider swapping one or two April days for days around 18–25 May.
2. **Unusual days.** Sort `day_stats.csv` by `rain_day_mm`. Late June has the first monsoon rain.
   Rainy days are fine, and useful variety, but note that SOLWEIG ignores rain on surfaces: it only
   sees the cloudier, weaker sun.
3. **Val days.** Is one of them hot? The headline test is about hot days, so val should contain at
   least one day above about 43 °C (6/03 qualifies).
4. **Scenario days.** The proposal adds the hottest train day and the dullest train day. A clear,
   mild day is also a reasonable choice. Keep it to 5 days in total: each scenario day costs about
   10× a normal day in SOLWEIG time.
5. **Optional sense check against a weather station:** a cleaned hourly set from 6 Delhi CPCB
   stations (June 2018–Oct 2019) is on Mendeley Data (doi:10.17632/bzhzr9b64v.1). It covers different
   years, so it can only check that ERA5's typical June afternoon looks plausible (air temperature
   and solar radiation in the same range). Skip it if short on time.

If you change the lists, re-run with a different number of training days if useful
(`--n-train 24`), or edit the lists by hand. Keep any day you add out of `test` and `buffer_excluded`.

### 4. Write `configs/splits.yaml` (15 min)

Create the file with your final lists. Tiles will be added to the same file later by Neeti; leave
the `tiles:` part as shown.

```yaml
# Train/val/test split. Reused by every script and model (AGENTS.md §5). Do not split pixels or patches.
days:
  hours_ist: [7, 18]                 # inclusive
  train: [2024-04-02, ...]           # 20-24 days
  val: [2024-04-10, 2024-04-17, 2024-06-03]
  test: [2024-05-28, 2024-05-29, 2024-05-31]
  buffer_excluded: [2024-05-27, 2024-05-30, 2024-06-01]
  scenario: [2024-05-28, 2024-05-29, 2024-05-31, ...]   # 5 days, get the tree variants
  decided: "2026-11-24, Soham: <one-line reason, e.g. proposal + swapped 2 April days for 20, 24 May>"
tiles: {}                            # filled in by Neeti (dataset builder task)
```

### 5. Estimate the SOLWEIG run time (10 min, needed for Phase 2)

With your final numbers: baseline runs = 24 tiles × (train + val + test days), plus tree variants =
24 tiles × 10 variants × 5 scenario days. Ask Neeti to time one tile-day on Neeti's laptop, or use
`scripts/04_run_solweig_tile.py` yourself once you have tiles. Write the estimate in the PR. If it's
over 30 minutes, the batch must be agreed with the team before it starts (AGENTS.md §10).

## Done when

- [ ] `configs/splits.yaml` written with all five lists and the `decided` line
- [ ] No day is in two lists; no `buffer_excluded` day is in train or val
- [ ] At least one val day above 43 °C; at least 3 dull days (< 5000 Wh/m²) in train
- [ ] `day_proposal.png` (re-generated if you changed lists) attached to the PR
- [ ] Run-time estimate in the PR description
- [ ] PR opened from `feature/prep-days`, Neeti asked to review
