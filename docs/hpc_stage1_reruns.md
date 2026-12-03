# Stage 1 reruns on the Plaksha HPC (seeds, matched baseline, C4 without shadow)

For whoever is on campus. This implements Part B of `docs/fixing_limitations.md`. You need the campus network and
about 10 minutes of hands-on time, and then 2.5–3 h of waiting.

## 0. Who should run it: Pragya

The Freiburg labels (8.7 GB) are already in `/scratch/pragya.singhal.pg26/physiheat/outputs/solweig_freiburg`, and
`~/physiheat` on her account already holds the code that produced the seed-0 results.

**Do not run `sync_to_hpc.sh`.** It re-streams all the labels. It is also unnecessary: the training code on branch
`feature/stage1-limitations` is byte-identical to the seed-0 code (this branch only adds docs and a laptop-side
script).

If Soham runs it instead, he first needs the labels on his account, which means Pragya's Mac must run
`DOMAIN=freiburg bash scripts/cluster/sync_to_hpc.sh <soham-user>`. Pragya running it is much simpler.

## 1. Log in and check the code is the seed-0 code (2 min)

```bash
ssh pragya.singhal.pg26@10.1.45.201
cd ~/physiheat
md5sum scripts/09_train_unet.py src/physiheat/models/physiheat_unet.py src/physiheat/models/schrodi_network.py \
       src/physiheat/data/dataset.py configs/model_ladder.yaml configs/splits_freiburg.yaml \
       scripts/cluster/job_train_freiburg.sh
```

It must print exactly:

```text
8b82658cf1b39df261664745ff717d7e  scripts/09_train_unet.py
1564a6ba582eae30e736129112749812  src/physiheat/models/physiheat_unet.py
0ac4fd9729b6f08d9888f12a5b99d0c0  src/physiheat/models/schrodi_network.py
575b26110c33ed91838ffd18ef7da1da  src/physiheat/data/dataset.py
7c34b21a97322ae3a8258aa0cd047ec0  configs/model_ladder.yaml
7df784c00dd865be4fdc4895c4f62487  configs/splits_freiburg.yaml
2b9871b6986f6029818e3632d924e028  scripts/cluster/job_train_freiburg.sh
```

If any line differs, stop and tell Neeti: new seeds must come from the same code as seed 0.

Also confirm the labels are still there, because `/scratch` can be purged:

```bash
ls /scratch/$USER/physiheat/outputs/solweig_freiburg | wc -l      # expect 45 (35 train + 5 val + 5 test areas)
du -sh /scratch/$USER/physiheat/outputs/solweig_freiburg          # expect ~8.7G
```

## 2. Submit two jobs, one per lane (2 min)

The course QOS allows at most 2 jobs queued or running, with 4 h each. Each lane is therefore **one** Slurm job that
runs several trainings one after another. `job_train_freiburg.sh` works as a plain bash script inside the allocation,
so nothing new has to be copied to the cluster. Paste both commands from `~/physiheat`:

```bash
cd ~/physiheat
R=$HOME/physiheat-runs
SB="--account=msai-ai-dl --partition=rtx --gres=gpu:1g.24gb:1 --cpus-per-task=8 --mem=32G --time=04:00:00"

# Lane A, ~2 h 40 min: C2 seeds 1-2, then C4 without the shadow input
sbatch $SB --job-name=physiheat-laneA --output=%x-%j.out --wrap "
  bash scripts/cluster/job_train_freiburg.sh C2 1 ;
  bash scripts/cluster/job_train_freiburg.sh C2 2 ;
  RUN=$R/freiburg-C4-s0-noshadow bash scripts/cluster/job_train_freiburg.sh C4 0 --no-shadow "

# Lane B, ~3 h: C0 seeds 1-2, C0 with matched updates, then C4 seeds 1-2 (the last one may not fit; that is fine)
sbatch $SB --job-name=physiheat-laneB --output=%x-%j.out --wrap "
  bash scripts/cluster/job_train_freiburg.sh C0 1 ;
  bash scripts/cluster/job_train_freiburg.sh C0 2 ;
  RUN=$R/freiburg-C0-s0-bs16-ep20 BATCH_SIZE=16 EPOCHS=20 bash scripts/cluster/job_train_freiburg.sh C0 0 ;
  bash scripts/cluster/job_train_freiburg.sh C4 1 ;
  bash scripts/cluster/job_train_freiburg.sh C4 2 "
```

| Lane | Order (most important first) | Time per run (from the seed-0 logs) |
| --- | --- | --- |
| A | C2 s1 → C2 s2 → C4 `--no-shadow` | 50 + 50 + 57 min |
| B | C0 s1 → C0 s2 → C0 batch 16 × 20 epochs → C4 s1 → C4 s2 | 17 + 17 + 35 + 57 + 57 min |

- **Main claim secured:** after about 1 h 45 min, when C0 seeds 1–2 and C2 seeds 1–2 are done.
- **Total cost:** about 6.5 GPU-hours of the 30 h/month course budget.
- The `;` between runs means one failed run does not stop the rest of its lane.
- If lane B hits the 4 h wall during C4 s2, only that run is lost. Ignore it, or resume it later:
  `RUN=<that folder> sbatch scripts/cluster/job_train_freiburg.sh C4 2 --resume`.
- `C4 --no-shadow` drops the shadow input and the physics prior. Its loss still uses shadow edges as weights during
  training, but shadow is never an input, so it is a valid "without shadow" model at inference.

## 3. Watch (optional)

```bash
squeue -u $USER                                   # both lanes should show R (running)
tail -f physiheat-laneA-*.out                     # epoch lines, then "[eval] test ..." and "[done] <run folder>"
grep -h "\[eval\] test \|\[done\]" physiheat-lane*.out   # quick summary of what has finished
```

Each finished run prints a line like `[eval] test n= 180 MAE ...`. If a run prints a Python traceback, copy it to the
group; don't retry blindly.

## 4. Copy results back and push (5 min, from the Mac, on campus)

The checkpoints (`*.pt`) stay on the HPC. Only metrics, norms and logs go into the repo, as for seed 0.

```bash
cd <repo>
git fetch && git switch feature/stage1-limitations && git pull
H=pragya.singhal.pg26@10.1.45.201
# every Freiburg run folder made after seed 0 (the seed-0 folders are already in the repo; rsync skips identical files)
rsync -av --exclude '*.pt' --exclude 'last.*' "$H:physiheat-runs/freiburg-*" results/freiburg/
rsync -av "$H:physiheat/physiheat-lane*.out" results/freiburg/logs/
python scripts/12_aggregate_seeds.py          # writes results/freiburg/RESULTS_seeds.md (mean ± sd over seeds)
git add results/freiburg && git commit -m "Add Stage 1 seeds 1-2, matched-update C0 and C4 no-shadow runs" && git push
```

Then tell Neeti. She updates `RESULTS.md`, the HTML guide and `docs/project_description.md` from
`RESULTS_seeds.md`, and deletes each limitation that the new runs removed (`docs/fixing_limitations.md`, Part B
table).

## 5. What to check in `RESULTS_seeds.md`

| Row(s) | Question | If yes |
| --- | --- | --- |
| `C0` vs `C2` (3 seeds each) | Do the test MAE ranges (mean ± sd) not overlap? Does the per-hour check say "12 of 12"? | The "beat the baseline" claim stands on 3 seeds. |
| `C0 bs16 ep20` vs `C2` | Is C2 still clearly lower? | Remove the "unmatched training budget" limitation (the optimiser difference remains; it is the paper's own). |
| `C4 no-shadow` vs `C4` | How much worse is C4 without shadow? | Report it as the shadow input's share of C4's gain. |
| `C4` (3 seeds) | What is the sd? | Report C4 as mean ± sd. |
