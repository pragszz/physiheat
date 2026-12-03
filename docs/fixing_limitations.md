# Fixing the Stage 1 limitations

Written 3 Dec 2026, after reviewing the Freiburg seed-0 results (`results/freiburg/`).

Work in this order:

1. **Part A, rewording.** Do it first and always. It needs no training and makes the report correct whatever happens
   with the HPC.
2. **Part B, retraining.** Optional. Each run that finishes replaces a limitation with a result, and anything
   unfinished keeps its Part A wording.

---

## Part A: rewording (no training)

### A1. Replace the "4.7× better than the baseline" claim (must do)

C4 gets SOLWEIG's shadow map and C0 does not, so C4 vs C0 is not a like-for-like comparison. The fair
"beat the baseline" claim is C2 vs C0: identical inputs, −39 %.

| File | Current text | Replace with |
| --- | --- | --- |
| `results/freiburg/RESULTS.md` line 42 | "On `test` its MAE is 0.88 °C, against 4.11 °C for the Schrodi baseline (about 4.7× lower) and 2.22 °C for LightGBM." | "On `test` its MAE is 0.88 °C, against 2.22 °C for LightGBM, which gets the same shadow map (2.5× lower). Against the Schrodi baseline (4.11 °C) the like-for-like comparison is C2, which has the same inputs: 2.52 °C (−39 %)." |
| `docs/physiheat_project_guide.html` line 188 (status card) | "C4 test MAE 0.88 °C, 4.7× lower than the baseline" | "Same inputs: C2 2.52 vs C0 4.11 °C (−39 %). Best model, C4: 0.88 °C" |
| guide line 725 | "Test MAE 0.88 °C against 4.11 °C for the reproduced baseline, about 4.7 times lower." | "Test MAE 0.88 °C, 2.5× lower than LightGBM with the same shadow input (2.22 °C). With identical inputs to the baseline, C2 reaches 2.52 °C against C0's 4.11 °C." |
| guide line 820 (summary) | "We reproduced the NeurIPS 2023 baseline…" / "FiLM halved the baseline's error" / "…0.88 °C, 4.7 times lower than the baseline." | "We retrained the NeurIPS 2023 baseline (its reported 1.93 K was not reproduced; see limitations)…" / "FiLM cut the baseline's error by 39 % with identical inputs" / "…0.88 °C, 2.5 times lower than LightGBM with the same shadow input." |
| guide line 858 (Q&A) | "C4 beat C0 by 4.7×." / "Training length is already ruled out" | "C4 is far better than C0, but it gets the shadow map." / "Longer training of C0 did not help (20 epochs: 4.43 °C), but the number of updates and the optimiser still differ between C0 and our models." |

**Headline for the report:**

> On the baseline's own Freiburg data, scored on unseen areas and held-out heatwave days, our multi-scale FiLM U-Net
> (C2) reduces Tmrt error from 4.11 °C (Schrodi et al. 2023, retrained) to 2.52 °C, a 39 % reduction with identical
> inputs. Given the hourly shadow map and a physics prior as well (C4), error falls to 0.88 °C (R² 0.995), 2.5× lower
> than a LightGBM baseline given the same shadow input (2.22 °C).

### A2. Partly offset the single seed with the per-hour data (must do; data already exists)

From the `by_hour` field in the metrics JSONs:

- C2 beats C0 in **all 12 test hours**, against **both** C0 runs. C2 is 1.68–3.07 °C; C0 is 2.06–5.43 °C.
- C4 beats LightGBM in every hour.

Add to the results section:

> "Although single-seed, C2's improvement over C0 holds in all 12 test hours and against both C0 training lengths,
> and C4's improvement over LightGBM holds in every hour."

### A3. Soften the ladder conclusions (must do)

| Current claim | Reword as |
| --- | --- |
| "C1 is worse than C0" / "attention doesn't help" | "C1 and C3 showed no measurable gain over C0 and C2 in a single-seed run; the differences (0.25–0.6 °C) are within run-to-run variation (C0's two runs differ by 0.3 °C)." |

### A4. Label the Delhi Schrodi number (must do)

Wherever the Delhi table appears (`docs/project_description.md` already done), the 2.80 °C row must read
"Schrodi-style U-Net (earlier simplified network, not the paper baseline)". Alternatively, drop the row.

### A5. Limitations paragraph (must do; trim any item that Part B later fixes)

> All results are from a single seed (seed 0); differences below ~0.5 °C are not interpreted. **[B1]** Training budgets
> were not matched: C1–C4 used AdamW with batch 16 for 20 epochs (≈11.5k updates), while C0 used its paper's Adam setup
> with batch 32 for 10 and 20 epochs (≈2.9k–5.8k updates); C0's longer run improved validation but not test error
> (4.11 → 4.43 °C). **[B2]** C1–C3 predict Tmrt directly in °C, while C0 rescales its output with training statistics;
> this slows our models' early training (epoch-1 loss 12–17 vs 5.7 °C) and, if anything, disadvantages them. **[B5]**
> C4 and LightGBM receive SOLWEIG's hourly shadow map, so they depend on SOLWEIG's shadow-casting step at inference
> time, and C4's components (shadow, prior, composite loss) were not ablated separately. **[B3, B4]** Our retrained
> baseline does not reproduce the 1.93 K reported by Schrodi et al. (4.59 °C under their 256 px protocol), likely
> because the labels were regenerated with a newer SOLWEIG, the DEM was estimated, 21 of their 56 training areas are
> missing from the public archive, and our test covers daylight hours on heatwave days rather than all hours. Three of
> the five validation areas border a test area; validation is used only for checkpoint selection and affects all
> models equally. The models emulate SOLWEIG and inherit its assumptions; the labels are simulations, not
> measurements.

### A6. Time the shadow step (nice to have; ~15 min on Pragya's Mac, no training)

On one Freiburg tile and one day, time SOLWEIG with shadow output only against a full Tmrt/UTCI run. That turns
"C4 depends on SOLWEIG's shadow" into a number:

> "the shadow step takes X s of SOLWEIG's Y s per tile-day; the network then adds 33 ms per hourly map".

---

## Part B: retraining (only if time allows)

**Rule: do not change any code before or during these runs.**

- New seeds must come from exactly the same code as the seed-0 results, or they cannot be averaged with them.
- Edits to `.md` and `.html` files are fine.
- The sync script ships `git archive HEAD`, so commit only documentation changes.

**Step-by-step HPC instructions, with both lanes as two single `sbatch` commands: `docs/hpc_stage1_reruns.md`.**
After the runs, `python scripts/12_aggregate_seeds.py` builds the mean ± sd table.

The course QOS allows 2 jobs at a time. Run two lanes:

- **Lane 1:** B1a → B1c → B3 → B4.
- **Lane 2:** B1b → B1d → B2.

| Priority | Job | Command (from `~/physiheat` on the HPC) | GPU time | Fixes |
| --- | --- | --- | --- | --- |
| **B1a** | C0 seed 1 | `sbatch scripts/cluster/job_train_freiburg.sh C0 1` | ~17 min | single seed (headline) |
| **B1b** | C2 seed 1 | `sbatch scripts/cluster/job_train_freiburg.sh C2 1` | ~50 min | single seed (headline) |
| **B1c** | C0 seed 2 | `sbatch scripts/cluster/job_train_freiburg.sh C0 2` | ~17 min | single seed (headline) |
| **B1d** | C2 seed 2 | `sbatch scripts/cluster/job_train_freiburg.sh C2 2` | ~50 min | single seed (headline) |
| **B2** | C0 with matched updates | `BATCH_SIZE=16 EPOCHS=20 sbatch scripts/cluster/job_train_freiburg.sh C0 0` | ~35 min | unmatched training budget |
| **B3** | C4 without shadow (also disables the prior) | `sbatch scripts/cluster/job_train_freiburg.sh C4 0 --no-shadow` | ~57 min | how much of C4's gain comes from the shadow map |
| **B4** | C4 seeds 1 and 2 | `sbatch scripts/cluster/job_train_freiburg.sh C4 1`, then `C4 2` | ~57 min each | single seed (C4) |

Timing:

- **B1a–B1d plus B2** secure the main claim in about **1 h 45 min** of wall time.
- **Through B3:** about 2.6 h.
- **Everything:** about 3.5 h, roughly 6–7 GPU-hours of the 30 h monthly budget.

### What each finished run changes in the report

| Run done | Result to report | Limitation removed |
| --- | --- | --- |
| B1a–B1d | C0 and C2 as mean ± sd over 3 seeds. If the ranges don't overlap, the claim stands on 3 seeds. | "single seed" for the headline (keep it for C1, C3 and C4 unless B4 runs) |
| B2 | C0 at the same number of updates as C2. If it is still clearly worse, state that. | "training budgets were not matched" (the optimiser still differs; it is the paper's own setup, so say so) |
| B3 | C4 against C4 `--no-shadow`: the share of C4's gain due to the shadow map | half of "C4's components were not ablated" (the prior and loss stay unablated unless `--no-residual` and `--loss l1` also run) |
| B4 | C4 as mean ± sd | "single seed" for C4 |

### Not fixable in time; keep the A5 wording

| Limitation | Why |
| --- | --- |
| C1–C3 output scaling | The fix (rescaling with label mean/std, as C0 does) changes code. It would mean retraining C1–C3 on all seeds and could not be mixed with the existing runs. It only handicaps our models, so state it and leave it. |
| 1.93 K not reproduced | The original SOLWEIG labels are not public. The only route is the authors' reply to `docs/email_freiburg_authors.md`. |
| Validation areas border test areas | Needs a new split and retraining of every model. It affects all models equally. |
| Labels are simulations | Inherent to an emulator benchmark. |

### After the runs

1. Copy the new run folders from `~/physiheat-runs/` into `results/freiburg/`, the same way as the seed-0 runs.
2. Recompute the tables with mean ± sd over seeds.
3. Update `results/freiburg/RESULTS.md`, `docs/physiheat_project_guide.html` and `docs/project_description.md`.
4. Delete from the A5 paragraph each limitation that its run removed.
