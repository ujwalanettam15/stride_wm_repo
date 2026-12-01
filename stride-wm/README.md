# Prediction Stride in Latent World Models

Does the stride k of a latent world model (predict z<sub>t+k</sub> from z<sub>t</sub> and the k actions
a<sub>t</sub>..a<sub>t+k-1</sub>) change prediction accuracy and planning success on single-cube
pick-and-place? Built on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel)
(pinned to `21446f1`): its DINO-WM predictor, single-cube OGBench env, expert policy and CEM solver
are imported unchanged. Everything this repo adds is the stride / action-chunk logic and the
evaluation around it.

## New changes 

Full results in "Failure and error analysis" and
"Changes to the original design"

- **Planning evaluation (`eval_plan.py`) was fixed.** The goal offset now equals the planning horizon,
  CEM candidates are clamped to the env's action bounds before they are scored, and start/goal pairs must
  start at least 8 cm apart. A random-action planner (`--ckpts random`) is the new null baseline.
- **Statistics were tightened.** Open-loop `±` is now the s.e. over held-out *episodes*; planning success
  gets Wilson intervals and a progress-toward-goal table.
- **Three optional model/training switches were added, all off by default** (the headline models are
  unchanged): `--residual`, `--unroll`, `--dinowm-emb`. They exist for the ablations.
- **New tools:** `scripts/analyze_failures.py`, `run_ablations.sh`, `stride/cost.py`, `stride/stats.py`,
  `tests/test_utils.py`; `eval_openloop.py` gained `--shuffle-actions` and `--probe-grid`.
- **A100 run (next experiments).** `run_a100.sh` + `slurm_a100.sbatch` run the GPU plan in ~40 GPU-hours
  (section below), hypothesis tests first. New: the stride-vs-accumulation ablation and error carry-over
  decomposition (`scripts/eval_compounding.py`, `stride/compound.py`), candidate planning costs and an
  offline check that picks one before any planning run (`scripts/fit_cost.py`, `eval_plan.py --cost`),
  resumable planning, `--tf32`, and two pre-flight checks (`scripts/check_cache.py`, `scripts/check_port.py`).
- **Second A100 run: why planning fails.** `run_a100_2.sh` (section below). New: the same CEM planner with the
  simulator as its model (`scripts/eval_oracle.py`, `stride/planning.py: SimCost`), planning toward closer goals
  and with a 9x search budget, and seeds 1-2 for the single-seed comparisons. Pair selection and resuming moved
  to `stride/planning.py` so both planners use identical pairs (checked: same pairs and rows as before);
  `eval_plan.py` skips a model whose stride does not divide the horizon; reports label the simulator planner
  and non-default search budgets; `tests/test_planning.py`. Later: submitted as a batch job (`submit_a100_2.sh`),
  simulator stages in the background next to the GPU stages (NYU Torch cancels jobs under 10% GPU use), one
  planning file per writer (`scripts/plan_log.py`, `tests/test_plan_log.py`), GPU use in the trace.
- **Third A100 run: fix the cost, then plan again.** `run_a100_3.sh`, submitted with `submit_a100_3.sh` (section
  below). New: frames from random and noisy actions with their true state (`scripts/collect_rand.py`), the cube probe
  refit on them, linear or a small MLP, checked on held-out frames before planning (`scripts/fit_probe_rand.py`), and
  the cost that uses it (`--cost probe_cube_rand`, parameters in `<cache>/cost_rand.pt`; a cost file holding the
  wrong probe is refused). `plan_log.py merge` also reads per-process files; `submit_a100_2.sh` takes `SCRIPT=`.

## Results history (each run has its own folder; nothing is overwritten)

| run | folder | machine | data / model | what it answered |
|---|---|---|---|---|
| CPU pilot | `results_cpu_pilot/` | 2 CPU cores | 120 episodes, 4×4 patches, 4.9M params, 5k steps, 1–2 seeds | pipeline works end to end |
| Prelim | `results/` | M1 Pro | 120 episodes, 8×8, 4.9M params, 5k steps, 2 seeds; old planner | 4×4 pooling was not hiding contact detail; old planner had 3 bugs |
| Full laptop run | `results_mac/` | M1 Pro, ~26 h | 250 episodes, 8×8, 22M params, 20k steps, 3 seeds; fixed planner | E1–E4: coarser stride lower error; encoder tie; no planner beats random; cost tracks the arm. `compounding.md` (added later, same checkpoints): the coarse-stride advantage is all in carried-over error |
| A100 run | `results_a100/` | 1× A100, 14.8 h | same settings as the laptop run; episodes regenerated on the cluster (models within 2–5% of the laptop's) | equal-span training halves the stride gap at 40 steps (spread 0.242 → 0.106) but k=8 stays best, and per-call error does not favour coarse strides; a cost that tracks the cube 2× better plans no better than the original or random; residual prediction is worse everywhere; models use their actions; width effects within seed noise |
| Second A100 run | `results_a100_2/` | 1× A100, 4 sessions (last: a 46 min batch job) | first run's data and models, plus 12 seed-1/2 models | why planning fails: with perfect predictions the planner solves 23/30 using the true cube distance, but only 2/10 using our learned costs (7/10 true cost on the same pairs), so **the learned cost is the bottleneck**; closer goals and 9× search do not help; E4 tie and width effects hold over 3 seeds |
| Third A100 run | `results_a100_3/` | 1× A100, 110 min batch job | second run's data and models; cube probe refit on random/noisy-action frames | the refit probe halves the cube error off expert frames and doubles perfect-prediction planning (2/10 → 4/10; 8/20 vs 15/20 for the true cube distance), but the learned models plan no better (32/360 vs 30/360), so **their predictions are now the limit**; stride does not change planning success, and k=8 needs 8× fewer model calls than k=1 |
| A100 scale-up (optional) | `results_a100_16x16/` | 1× A100 | 16×16 patches | does it hold at full resolution? (only if hours remain) |

Each run's code is the commit that added its folder (`git log -- <folder>`); A100 logs in
`results_a100/run_logs/` start with the commit they ran.

The laptop run's 18 checkpoints are in `results_mac/checkpoints/` (1.5 GB; copy them to `runs/` to rerun its
scripts), its small cache files (`cost.pt`, `meta.npz`, phase thresholds, encoder settings) in
`results_mac/cache/`, and its logs in `results_mac/run_logs/`. Its episodes and latents
(`data/cube_single.h5`, `data/cache/z.npy`, 10 GB) were deleted to free disk space; `scripts/collect.py` and
`scripts/encode.py --device cpu` rebuild them from seed 0 in ~30 min (exact commands in
`results_mac/run_logs/run_mac_250.sh`).

## Running on one A100 (HPC, ~40 GPU-hours)

`run_a100.sh` is ordered by what the progress-update feedback asked for: experiments that can confirm or
falsify an explanation run first, at the laptop's settings (8×8 patches, 250 episodes, 20k steps), so
results are directly comparable with `results_mac/`. Scaling up to 16×16 patches is optional and last.
Each stage skips work whose output exists, so resubmitting the same job after a time limit or crash resumes.

| stage | explanation it tests | what would falsify it | est. hours (fp32) |
|---|---|---|---|
| `setup`, `data` | – (versions, tests; collect if missing, encode 8×8, cache check) | – | 0.2–1 |
| `base8` | port check: 6 seed-0 models must match the laptop's validation losses on the same data | – (stops the run if training behaves differently) | ~0.75 |
| `compound` | "coarse strides win because they chain fewer calls, not because they learn better dynamics" | the stride ordering survives when every stride is trained on the same 16-step chained span (k = 1, 2, 4, 8; 3 seeds) | ~13 |
| `cost` | – (fits the candidate planning costs, offline check, picks one) | – | minutes |
| `plan8` | "planning fails because the latent cost tracks the arm, not the cube" | the chosen cost does not beat the random-action null either (30 pairs; same pairs replanned with the original cost as the control) | ~4.7 |
| `ablate8` | "the E4 null hides an embedding-width effect" (A2); "models drift a static cube" (A3); "models use their actions", "4×4 probe pooling hides detail" (A4) | width-matched models still tie; residual models still lose to copy-last in Reach; shuffled actions do not raise the error | ~1.5 |

Total ≈ 21 h in plain fp32. `TF32=1` (the default in the script) uses the A100's TF32 tensor cores and
should roughly halve the GPU-bound stages. Hours are extrapolated from the M1 Pro run; `base8` prints the
measured speed and the projected time for `compound` before that stage starts.

Optional scale-up to 16×16 patches (only with hours to spare; not in the default stages):
`STAGES="data16 timing16 train16 openloop16 plan16" SEEDS="0" bash run_a100.sh`
(6 models × ~37 min, open loop, ~5.5 h of planning).

**Stride vs error accumulation (`compound`).** Two measurements, both in `results_a100/compounding.md`:

1. *Equal-span ablation.* Default models are trained on one k-step transition, so a k=1 model is never
   trained on its own outputs but is chained 40 times at test time. Here every stride is trained on the
   same 16-step chained loss (`--unroll 16/k`: k=1 ×16, k=2 ×8, k=4 ×4, k=8 ×2), so all models have seen
   their own outputs over the same span and only the stride differs. The table reports the spread across
   strides with default and with equal-span training.
2. *Error carry-over decomposition* (`scripts/eval_compounding.py`, no training needed). Each call's error
   is split into fresh error (the call given the true previous latent) and propagated error (the part
   that comes from its input being a prediction). If the coarse strides' advantage sits in the
   propagated part while their fresh error is equal or worse, they win by chaining fewer calls.

Laptop result (`results_mac/compounding.md`, 18 checkpoints, 1,007 held-out starts, depth 40): fresh error
per call rises with stride (k=1 0.113, k=8 0.148) while propagated error falls (k=1 0.383, k=8 0.084). The
whole advantage of coarse strides is in the propagated part; per call they predict slightly worse. This is
an accounting of where the error sits, not an intervention: the equal-span ablation is the causal test.

**Planning cost (`cost`, `plan8`).** On true latents the original latent-MSE cost ranks frames by arm
distance (Spearman ρ 0.83) far better than by cube distance (0.28), so planners are rewarded for matching
the arm pose. `fit_cost.py` fits three alternatives on training episodes (patch-weighted MSE,
probe-decoded cube distance, cube + end-effector distance), checks them on held-out episodes, and picks
the highest cube ρ. On the laptop's 8×8 cache: latent 0.28, patch-weighted 0.34, probe cube 0.59 (chosen),
probe cube + EE 0.46 cube / 0.89 EE.

**Steps on the cluster**

```bash
git clone https://github.com/ujwalanettam15/stride_wm_repo.git          # existing clone: git pull
cd stride_wm_repo/stride-wm
python3.12 -m venv .venv && source .venv/bin/activate              # or your cluster's conda/module setup
pip install -r requirements.txt                                     # Linux torch 2.7.1 wheels are CUDA 12.6 builds
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-small')"  # login node: cache the weights
```

Recommended: copy the laptop's episodes and 8×8 latents so both runs use identical frames (the port check
is then exact, and collection is skipped). No longer possible: the laptop's copy was deleted after the A100
runs, so collect on the cluster instead. It was, from the laptop, in `stride-wm/`:

```bash
rsync -avP data/cube_single.h5 data/cache <user>@<hpc-host>:<path>/stride_wm_repo/stride-wm/data/
```

Then edit the lines marked `CHANGE` in `slurm_a100.sbatch` (GPU request syntax, account, time) and submit.
If you built `.venv` inside a Singularity/Apptainer container, the job must run inside the same container:
get the image path with `echo $SINGULARITY_CONTAINER` in the container shell and pass it as `SIF` (plus any
`--overlay`/`--bind` options your cluster uses as `SIF_OPTS`):

```bash
mkdir -p logs && sbatch slurm_a100.sbatch          # log: logs/stride-a100-<jobid>.out
SIF=/path/to/image.sif sbatch slurm_a100.sbatch    # if .venv was built inside a container
```

Useful variables: `STAGES="data base8 compound"` (run a subset), `TF32=0`, `SEEDS="0 1"` (seeds of the
compounding ablation), `SPAN=8` (shorter chain, about half the cost), `PAIRS=20`,
`DRY_RUN=1 bash run_a100.sh` (print every command without running). If the cluster splits work into
shorter jobs, submit the same file repeatedly. Outputs: `results_a100/` (`compounding.md`, `summary.md`,
`failure_analysis.md`, `cost_check.md`, and `run_logs/` with a copy of everything each job printed),
checkpoints in `runs8/`. Disk: ~12 GB (episodes 7.6 GB, 8×8 latents 2.5 GB, checkpoints ~2 GB); the
16×16 scale-up adds ~12 GB.

**Sending results back.** Result tables, figures and run logs are tracked by git; checkpoints (`*.pt`) and
data stay on the cluster (ignored). After a job, on the cluster (pushing needs a GitHub token or SSH key there):

```bash
git add results_a100 && git commit -m "A100 run: <stages> (job <jobid>)" && git pull --rebase && git push
```

No GitHub access on the cluster: copy `results_a100/` to the laptop instead
(`rsync -avP <user>@<hpc-host>:<path>/stride_wm_repo/stride-wm/results_a100 .`) and commit it there.
Commit after each job, not only at the end, so the history shows how the results changed.

If MuJoCo fails to render on the compute node, try `export MUJOCO_GL=osmesa` (slower). If the DINOv2
download fails inside the job, run the `from_pretrained` line above on a login node first; the sbatch file
sets `HF_HUB_OFFLINE=1` so jobs use the cached weights.

The `data` stage also runs `scripts/check_render.py`: planning renders its current frames on the cluster and
compares them with goal frames from the dataset (rendered on the laptop). It reports how different the
cluster's renders are, as a fraction of a one-step change; the laptop that collected the dataset scores 0.09
(reset-from-state does not reproduce the arm's edges exactly), so only a clearly higher number matters.

## Second A100 run: why planning fails (`run_a100_2.sh`, ~3 GPU-hours)

The first A100 run ruled out the planning cost: a cost that tracks the cube twice as well (rank correlation
0.57 vs 0.30) planned no better than the original or than random actions. It also showed that a model with
half the prediction error (k=8 vs k=1) plans no better, which points away from the world model. This run tests
the remaining explanations, most informative first. Each stage skips finished work, so re-running resumes.

**Results** (`results_a100_2/summary.md`, `failure_analysis.md`; three interrupted sessions, then a batch job):

- With the simulator as its model and the true cube distance as its cost, the planner solved **23 of 30** pairs at
  40 steps, against 13/180 and 17/180 for the learned models, 1/30 for random actions and 26/30 for expert replay.
  The planner, search budget and horizon can solve the task.
- On the first 10 of those pairs, the same planner with perfect predictions but **our learned costs** solved **2/10**
  with the latent cost and **2/10** with the probe-cube cost, against **7/10** with the true cube distance (expert
  replay 8/10, random 1/10, learned models 0–2/10). Five pairs went from solved to failed, none the other way, and
  both costs' successes include a pair random actions also solves. With the latent cost the cube never moved in 5
  of 10 pairs. **The learned cost is the bottleneck**; whether the learned models also limit planning can only be
  measured once the cost works (with our cost they match perfect predictions).
- 9× search (300 × 30) for k=8: 13% and 7% vs 10% and 10%. Closer goals: the learned models stay at 10–17% at 16
  and 24 steps. The simulator planner does worse there (10/30 and 13/30), probably because those episodes get
  2 × d steps and a d-step look-ahead, so closer goals are not a fair easier test.
- Three seeds: chunk vs DINO-WM conditioning at k=5 tie (0.315 vs 0.316 latent MSE at 40 steps); embedding-width
  differences stay within the seed spread; training on several chained steps lowers the 40-step error at every k.
- The final batch job ran 46 min at 19% average GPU use (9% in its first 10 minutes, close to the 10% limit).

**GPU use.** NYU Torch cancels a job whose GPU use stays low for 2 hours: below 10% on most nodes, below 50–60% on
`gl*`/`gh*`/`ga*`/`gr*` nodes ([Torch Slurm docs](https://services.rt.nyu.edu/docs/hpc/submitting_jobs/slurm_submitting_jobs/),
"Low GPU Utilization Policy"). The simulator planner uses no GPU at all. Three sessions were cancelled: the 12
background trainings finished after ~1.7 h and the simulator planner then ran on its own. Now the simulator stages
run in the **background**, next to the GPU stages in the foreground, and the job waits for them at the end. Every
30 s `*_trace.tsv` next to the log records memory and GPU use; every 10 minutes the log prints the 2-hour average.

| stage | where | question | what the outcomes mean | result |
|---|---|---|---|---|
| `seeds` | GPU | seeds 1 and 2 for E4 (chunk vs DINO-WM at k=5) and A2 (embedding width), which the first run trained with seed 0 only (12 models) | turns the single-seed "within noise" results into a 3-seed answer | E4 tie and width results hold |
| `near` | GPU | do the models plan better toward **closer goals** (16 and 24 steps)? k = 1, 2, 4, 8, both costs, with replay and random at each distance | success rises as goals get closer → long-range predictions are too blurry (cube error at 40 steps is 3.5–6.5 cm, the success radius 4 cm) | no: 10–17% at every distance |
| `budget` | GPU | does **more search** help? k=8 with stable-worldmodel's default budget, 300 samples × 30 iterations (9× the first run's), both costs | success rises → the planner was not searching enough | no: 13% and 7% |
| `eval` | GPU | open loop for every model, final report | – | done |
| `oracle` | background | can this planner solve the task with **perfect predictions**? Same CEM, budget, pairs and replanning, but candidates are executed in the simulator and scored by the true cube distance (`eval_oracle.py --cost true_cube`) | fails too → the planner/task setup is the bottleneck; succeeds → the learned models are | 23/30 |
| `near_oracle` | background | the same at the closer goals | reference for `near` | 10/30 (16), 13/30 (24) |
| `oracle_z` | background | perfect predictions, **our learned costs**: the simulator planner scores the frame rendered at the goal depth with the latent and the chosen (probe-cube) cost, on the first `ZPAIRS=10` of the same pairs | succeeds → the learned model's predictions are the bottleneck; fails → our cost on DINOv2 features is (too) | fails: 2/10 each (true cost 7/10) |

Optional: `oracle_big`, the simulator planner with the 300 × 30 budget. It uses no GPU; run it next to GPU stages or
on a CPU-only node with `ALLOW_CPU=1 MUJOCO_GL=disable` (the true-cube planner never renders).

Planning rows go to `results_a100_2/plan_main.jsonl` (GPU stages) and `plan_sim.jsonl` (simulator stages), one file
per writer, because each planning script drops a half-written last row when it starts, which could cut off a row the
other process is still writing. `scripts/plan_log.py merge` rebuilds `results_a100_2/plan.jsonl` from both for every
report; it starts with the first run's rows (the same 30 pairs at 40 steps: pair selection is deterministic), so
`results_a100_2/summary.md` shows old and new planners side by side. Next to each run log: `*_sim.log` (simulator
stages) and `*_trace.tsv`.

**On the cluster: submit it as a batch job.** It keeps running when the browser or the VS Code server closes.
From a GPU session like the earlier ones (same `stride-wm/` folder as the first run), ssh to the node, because
`sbatch` is not available inside the code-server container, and submit. `submit_a100_2.sh` copies the session's
account, partition, GPU request, CPU count and memory, so the job lands on the same kind of node, and runs the script
in the same container (`slurm_a100.sbatch` with `SCRIPT=run_a100_2.sh`):

```bash
ssh ${SLURMD_NODENAME:-$HOSTNAME}
cd ~/stride_wm_repo/stride-wm && git pull --rebase && bash submit_a100_2.sh
```

Then the session can be closed. Watch with `squeue -u $USER` and `tail -f logs/stride-a100-2-<jobid>.out`. Useful
variables (passed to the job): `STAGES="near budget eval near_oracle"` (subset), `WORKERS=8` (simulator processes;
default = CPU cores − 4), `ZWORKERS`, `ZPAIRS=10`, `PAIRS=30`, `NEAR="16 24"`, `TIME=6:00:00`, `DRY_RUN=1`. Running it
in an interactive terminal still works (`nohup bash run_a100_2.sh > logs/run2.out 2>&1 &` inside the container),
but ends with the session. Send results back as before (download the folder).

## Third A100 run: fix the cost, then plan again (`run_a100_3.sh`, ~1.5 GPU-hours)

The second run showed the cost is the bottleneck: with perfect predictions the planner solves 7/10 pairs with the
true cube distance and 2/10 with either learned cost. The likely reason for the probe cost: its probe was fit on
expert frames only. There the cube rides in the gripper during transport, so cube and arm positions move together
and a linear probe can place the cube by reading the arm. The planner's candidates move the arm without the cube and
get scored as if the cube had moved. This run refits the probe on frames where arm and cube move independently,
checks it before any planning, then plans with it.

**Results** (`results_a100_3/summary.md`, `cost_rand_check.md`, `failure_analysis.md`; one 110 min batch job at
96–98% average GPU use):

- **The refit probe reads the cube better.** Kept: the MLP on the 8×8 grid. Cube error on held-out off-expert frames
  3.70 → 1.82 cm (arm > 10 cm from the cube: 3.72 → 1.77; expert frames: 2.37 → 1.54); rank correlation over
  planner-like candidates 0.64 → 0.70 (latent MSE 0.27). The old probe was partly fooled off expert frames.
- **With perfect predictions it doubles success.** On the second run's 10 `oracle_z` pairs: **4/10**, against 2/10
  for the old probe and for the latent cost and 7/10 for the true cube distance. On 20 pairs: **8/20** against
  15/20; every pair it solves the true cube distance also solves (7 pairs only the true cost solves, none the other
  way). Better, but still well short of the true cost.
- **The learned models plan no better with it.** k = 1, 2, 4, 8 over 3 seeds × 30 pairs: 10, 7, 6 and 9 of 90 with
  the refit probe against 7, 9, 5 and 9 with the old one (32/360 vs 30/360; random actions 1/30). Pair by pair the
  wins and losses balance (21 vs 19) and the final distance moves by less than 1 cm. The learned models only solve
  4–5 of the easier pairs. So once the cost is better, **the learned models' predictions are the limit**: their cube
  error at 40 steps (3.5–6.5 cm) is as large as the 4 cm success radius. A likely reason, not tested here: like the
  old probe, the models were trained on expert episodes only and have not seen what the planner's off-expert
  actions do.
- **Stride:** coarser strides predict better (cube error at 40 steps 6.5 cm for k=1, 3.5 cm for k=8) and need fewer
  model calls per plan (400 for k=1, 50 for k=8), with no measurable difference in planning success (7–11%).
  Seconds per plan in this run are inflated by five planners sharing the GPU; compare model calls, not seconds.

| stage | where | question | what the outcomes mean | result |
|---|---|---|---|---|
| `old` | GPU, background from the start | k = 1, 2, 4, 8, seeds 1 and 2, original probe cost | with seed 0 from the second run: a 3-seed baseline for the comparison below | 7, 9, 5, 9 of 90 (3 seeds) |
| `rand_data` | GPU + CPU | 3,000 training and 600 held-out start frames; 40 steps of random, held-random or noisy-expert actions; frames after 8, 16, ..., 40 steps with their true cube and arm state (`collect_rand.py` → `data/cache_rand/`) | – | 18,000 frames in 9 min; the cube moved > 2 cm in 25–31% |
| `fit` | GPU | refit the cube probe on expert + off-expert frames: linear on the 4×4 and 8×8 grids and a small MLP; the lowest held-out off-expert cube error is kept (rule fixed before planning). `cost_rand_check.md` compares old and new probes on held-out expert frames, off-expert frames, frames with the arm far from the cube, and the cube rank correlation over planner-like candidates | the old probe much worse off-expert → it was being fooled; the refit closes the gap → a cost worth planning with | MLP 8×8: off-expert cube error 3.70 → 1.82 cm, rank correlation 0.64 → 0.70 |
| `oracle_r` | background | perfect predictions + the refit probe, first `ZPAIRS=20` pairs (the first 10 are the second run's `oracle_z` pairs) | near 7/10 → the cost is fixed; still ~2/10 → probing DINOv2 features is not precise enough to plan with | 4/10 (old 2/10, true 7/10); 8/20 (true 15/20) |
| `new` | GPU | k = 1, 2, 4, 8 × seeds 0, 1, 2 with the refit probe, one process per seed side by side | success rises above the old cost → the learned models plan once the cost works; differences between k → stride matters for planning | 10, 7, 6, 9 of 90: no change, no stride effect |

All planning uses the second run's 30 pairs at 40 steps and search budget (100 × 10). Rows start from
`results_a100_2/plan.jsonl`, so `results_a100_3/summary.md` shows old and new costs side by side; each planning
process writes its own `plan_main_<tag>.jsonl` / `plan_sim.jsonl`. GPU use: planning processes run side by side from
the first minute, and the 2-hour average is printed every 10 minutes.

**On the cluster** (from a GPU session as before; `results_a100_2/` is now in git, so move the cluster's own copy away
first, once):

```bash
ssh ${SLURMD_NODENAME:-$HOSTNAME}
cd ~/stride_wm_repo/stride-wm && [ -d results_a100_2 ] && ! git ls-files --error-unmatch results_a100_2/summary.md >/dev/null 2>&1 && mv results_a100_2 ~/results_a100_2_backup; rm -f results_a100_2.tar.gz; git pull --rebase && bash submit_a100_3.sh
```

Then the session can be closed. Watch with `squeue -u $USER` and `tail -f logs/stride-a100-3-<jobid>.out`. Variables:
`STAGES`, `PAIRS=30`, `ZPAIRS=20`, `RSTARTS=3000`, `REVAL=600`, `SEEDS_NEW="0 1 2"`, `SEEDS_OLD="1 2"`, `TIME=4:00:00`,
`DRY_RUN=1`.

## Getting started (step by step)


### Step 0 — What you need

| | |
|---|---|
| OS | macOS (Apple silicon or Intel) or Linux. Windows is untested. |
| Python | **3.11 or 3.12** (3.13 needs the workaround noted in `requirements.txt`) |
| Tools | `git`, `python3 -m venv` (ships with Python) |
| Disk | roughly 6-10 GB free for the 120-episode run (≈3.5 GB of episodes, ≈1 GB of latents, checkpoints) |
| Network | needed on first use: `pip` packages, the pinned `stable-worldmodel` from GitHub, and the DINOv2 weights (`facebook/dinov2-small`, ≈90 MB, from Hugging Face) |
| GPU | optional. The scripts pick CUDA, then the Mac GPU (MPS), then CPU automatically. |

### Step 1 — Get the code

```bash
git clone https://github.com/ujwalanettam15/stride_wm_repo.git
cd stride_wm_repo/stride-wm          # the project is the stride-wm/ subfolder
# if the changes described above are on another branch, check it out: git checkout <branch>
```

### Step 2 — Install and check that it works

```bash
python3.12 -m venv .venv             # or python3.11
source .venv/bin/activate            # run this in every new terminal before anything else
pip install --upgrade pip
pip install -r requirements.txt      # several minutes: torch, mujoco, dm_control, stable-worldmodel @ 21446f1
python -c "import torch, stable_worldmodel, mujoco; print('imports ok')"
python -m pytest -q tests            # small CPU tests, no data needed; all should pass
```

If a test fails, stop and fix that first: the later steps depend on the code the tests cover.

### Step 3 — Look at the existing results (no data, no GPU, a minute)

The repo ships the outputs of the earlier runs, so you can regenerate the report and the failure analysis
without training anything. **Write the report to a scratch folder** (`--out`), because without checkpoints in
`runs/` it cannot rebuild the "Training" table and would overwrite the committed `results/summary.md`.

```bash
python scripts/analyze_failures.py                       # writes results/failure_analysis.md (sections 1-3)
python scripts/report.py --out /tmp/stride_report        # prelim tables + figures, written to /tmp
python scripts/report.py --openloop results_cpu_pilot/openloop.csv --plan results_cpu_pilot/plan.jsonl \
  --out /tmp/stride_report_pilot                         # same for the CPU pilot
```

Open `/tmp/stride_report/summary.md` and `results/failure_analysis.md`. The failure analysis is what
supports the "Failure and error analysis" section below; section 4 of it (is the planning cost informative?)
needs the latent cache from Step 5.

### Step 4 — Back up the committed results

Steps 5-6 overwrite files in `results/`. Keep the originals so you can compare:

```bash
cp -r results results_committed
rm results/plan.jsonl                # eval_plan.py APPENDS to its output file; start the new log empty
```

### Step 5 — Reproduce the prelim: data, latents, 12 models, E1/E4 (≈1 h on an M-series Mac)

```bash
bash run_prelim.sh
```

What it does, in order (you can also run the lines by hand; see the script):

1. `scripts/collect.py` — 120 expert episodes of the single-cube task → `data/cube_single.h5` (≈6 min, ≈3.5 GB)
2. `scripts/encode.py --pool 2 --n-eval 20` — frozen DINOv2 latents (8×8 patch grid), physical state and
   phase labels → `data/cache/`. The last 20 episodes are held out. Downloads the DINOv2 weights the first time.
3. `pytest` — the unit tests again.
4. `scripts/train.py` × 12 — the DINO-WM baseline and chunk models for k = 1, 2, 4, 5, 8, seeds 0 and 1,
   5,000 steps each (≈3 min each) → `runs/*.pt`. Training logs validation loss next to a copy-last reference.
5. `scripts/eval_openloop.py` — E1/E4: open-loop error by stride × depth × phase → `results/openloop.csv`
6. `scripts/report.py` — tables and figures → `results/summary.md`, `results/fig_*.png`

The script skips collection and encoding if `data/` already holds them. To start from scratch, delete `data/`.
Seeds are fixed, but GPU kernels are not bit-deterministic, so expect numbers close to, not identical with,
the committed ones.

### Step 6 — Planning (E2/E3, the slow part)

`run_prelim.sh` deliberately does not run planning. Two versions, depending on what you want:

**6a. Reproduce the committed E2/E3 table** (old planner: goal 25 steps away, 4 cm minimum start distance;
≈25-35 min for 5 pairs). Candidate clipping cannot be switched off, so even this will not match exactly:

```bash
python scripts/eval_plan.py --ckpts replay runs/*_s0.pt --offsets 25 --pairs 5 \
  --samples 100 --iters 10 --topk 10 --horizon 40 --replan 8 --allow-misaligned --min-start-cm 4
python scripts/report.py
```

**6b. Run the fixed planner** (goal = horizon, clipped candidates, ≥ 8 cm starts, random-action null).
This is the version to quote from now on. Use a new output file, since the script appends:

```bash
python scripts/eval_plan.py --ckpts replay random runs/*_s0.pt --horizon 40 --pairs 10 \
  --samples 100 --iters 10 --topk 10 --out results/plan_aligned.jsonl
python scripts/report.py --plan results/plan_aligned.jsonl
```

`replay` re-executes the logged expert actions (checks that env resets and the success test work);
`random` is the null planner. Read a model's success rate only next to the random row and the Wilson
interval. Cost scales with H/k, so k=1 is ≈8× slower than k=8 (9.3 s vs 1.2 s per plan in the prelim). Planning must render
frames the way the data was collected: pass `--fast-render` only if you also collected with it (`run_pilot.sh` does both).

### Step 7 — Full failure analysis, including the cost check

```bash
python scripts/analyze_failures.py --cache data/cache --plan results/plan_aligned.jsonl
```

Adds section 4: the rank correlation between the latent-MSE planning cost and the true cube / end-effector
distance to the goal. If the cube correlation is much lower than the end-effector one, the cost mostly
rewards moving the arm, which would explain planning failing for every stride.

### Step 8 — Ablations (A1–A4; run on A100 in `results_a100/` and `results_a100_2/`)

Needs Step 5 first (the script checks and refuses to start otherwise).

```bash
bash run_ablations.sh                                    # full set: several hours (estimate, not measured)
# a trimmed first pass:
SEEDS="0" SPAN=8 PAIRS=5 PLAN_CKPTS="runs/chunk_k1_s0.pt runs/chunk_k8_s0.pt runs/dinowm_k5_s0.pt" \
  bash run_ablations.sh
```

| ablation | what it trains / runs | question |
|---|---|---|
| A1 | each stride with `--unroll SPAN/k` (chained-step loss; a stride whose unroll would be 1 is skipped, it is the default model) | is k=1's deficit just compounding? |
| A2 | DINO-WM with a 64-d embedding; chunk with 10-d; chunk width 32 / 128 | is the E4 null hiding a width effect? |
| A3 | `--residual` for k = 1, 5, 8 and DINO-WM k=5 | does it stop the Reach-phase drift? |
| A4 | random-action null planner, `--shuffle-actions`, `--probe-grid 8` | do planners beat chance; do the models use their actions? |

Variant checkpoints carry a suffix (`chunk_k1-u16_s0.pt`, `chunk_k5-res_s0.pt`, …) and are kept out of the
headline tables; `summary.md` gets separate "Ablations" and "Action sensitivity" tables. The longest part is
A1 at k=1 (`SPAN` steps of backprop per training step); lower `SPAN`, `SEEDS` or `PLAN_CKPTS` to save time.
Settings are variables at the top of the script (`SEEDS`, `SPAN`, `PAIRS`, `PLAN_CKPTS`, `SMALL`).

### Step 9 — Where each result comes from

| result | file | produced by |
|---|---|---|
| E1 / E4 tables, probe errors, by-phase tables | `results/summary.md` ← `results/openloop.csv` | `eval_openloop.py` → `report.py` |
| Training loss table | `results/summary.md` ← `runs/*.pt` | `train.py` → `report.py` |
| E2 success + progress, E3 cost per plan | `results/summary.md` ← `results/plan*.jsonl` | `eval_plan.py` → `report.py` |
| Failure analysis (sections 1-4) | `results/failure_analysis.md` | `analyze_failures.py` |
| Ablation and action-sensitivity tables | `results/summary.md` | `run_ablations.sh` |
| Figures | `results/fig_e1_e4_depth.png`, `results/fig_e1_phase.png` | `report.py` |

### Step 10 — Full scale (GPU)

Same scripts at their defaults (22M-parameter predictor, 16×16 patches, 50k steps, 3 seeds, swm's CEM
budget). The commands are in "Other run configurations" below.

### If something goes wrong

| symptom | fix |
|---|---|
| `ModuleNotFoundError: stable_worldmodel` (or torch) | the venv is not active: `source .venv/bin/activate` |
| `pip` fails building `labmaze` | you are on Python 3.13; use 3.11/3.12 or follow `requirements.txt` |
| MuJoCo / OpenGL errors on Linux | `export MUJOCO_GL=egl` (or `osmesa`); install the system EGL/OSMesa libraries |
| "operator not implemented for MPS" | `export PYTORCH_ENABLE_MPS_FALLBACK=1` (the run scripts already set it) |
| out of memory in `eval_openloop.py` | lower `--batch` (default 256) |
| duplicated planning rows | `eval_plan.py` appends; delete or rename the `.jsonl` before re-running |
| `run_ablations.sh` says data or runs are missing | run `bash run_prelim.sh` first (Step 5) |
| numbers differ slightly from the committed results | expected: GPU nondeterminism, and the planner fixes (Step 6) |

## Layout

| file | what it does |
|---|---|
| `stride/model.py` | `StrideWM`: swm's DINO-WM `CausalPredictor` + action conditioning. `arch=chunk` (proposed): 2-layer transformer over the k actions → one 64-d embedding concatenated to every patch. `arch=dinowm` (original): k actions flattened → linear 10-d embedding (swm `Embedder`) |
| `stride/phases.py` | per-frame Reach / Grasp / Transport / Place / Other labels; thresholds fit once on training episodes by fixed rules |
| `stride/data.py` | latent cache, linear probe (latent → cube pose, end-effector pose, gripper), physical errors in cm / degrees |
| `stride/encoder.py`, `stride/env.py` | frozen DINOv2 ViT-S/14 (224 px, ImageNet norm, patch tokens); the swm cube env |
| `scripts/collect.py` | episodes from swm's `OGBCube-v0` + `ExpertPolicy` (noisy Markov oracle) in swm's HDF5 schema |
| `scripts/encode.py` | DINOv2 latents for every frame + state + phase labels → `data/cache/` |
| `scripts/train.py` | one model: single k-step transitions, MSE to the frozen latent at t+k, no rollout loss |
| `scripts/eval_openloop.py` | **E1/E4** open-loop latent MSE, cosine distance, probe error by stride × depth × phase; copy-last reference and probe floor |
| `scripts/eval_plan.py` | **E2/E3** MPC with swm's `CEMSolver`: success by goal offset, model calls and seconds per plan |
| `scripts/report.py` | markdown tables + figures → `results/` (headline tables use default-setting models only; ablations, controls and planning intervals have their own tables) |
| `scripts/analyze_failures.py` | failure analysis from saved outputs (no model, no simulator): where models lose to copy-last, error per call, seed divergence, planning success by start distance vs a random-action null, and whether the planning cost tracks the cube (`--cache`) |
| `stride/cost.py`, `stride/stats.py` | CEM goal cost (candidate clipping, goal-depth indexing); episode-clustered s.e. and Wilson intervals |
| `run_ablations.sh` | standalone prelim-scale runner for ablations A1–A4 (A100 ablations ran via `run_a100.sh` and `run_a100_2.sh`) |
| `tests/test_model.py` | shuffling the actions inside a chunk must change the prediction (both archs, k = 2, 4, 5, 8); rollout = repeated k-steps |

## Other run configurations (CPU pilot, full-scale GPU, Mac timing)

Apple-silicon prelim (what produced `results/`, ~1 h): `bash run_prelim.sh`.
CPU pilot (`results_cpu_pilot/`): `bash run_pilot.sh`.

Full scale (GPU): same scripts, with their defaults (DINO-WM-sized predictor, 16×16 patch grid,
swm's CEM budget 300 samples × 30 iterations × top 30):

```bash
python scripts/collect.py --episodes 1000 --steps 200          # or pass the LeWM cube .h5 to encode.py
python scripts/encode.py --h5 data/cube_single.h5 --out data/cache --n-eval 100
for s in 0 1 2; do
  python scripts/train.py --arch dinowm --k 5 --seed $s --steps 50000
  for k in 1 2 4 5 8; do python scripts/train.py --arch chunk --k $k --seed $s --steps 50000; done
done
python scripts/eval_openloop.py --ckpts runs/*.pt --horizon 80 --every 1
for H in 40 80; do   # goal offset = horizon by default (see "Changes to the original design")
  python scripts/eval_plan.py --ckpts replay random runs/*.pt --horizon $H --pairs 50 --out results/plan_H$H.jsonl
done
python scripts/report.py
```

### On an Apple-silicon Mac

`--device` defaults to CUDA, then the Mac GPU (MPS), then CPU, so nothing needs changing. MuJoCo
renders natively on macOS (no `MUJOCO_GL`, no `--fast-render`). A laptop GPU is far slower than a
data-center GPU, so `run_mac.sh` runs a mid-scale version: 8×8 patch grid (`--pool 2`),
DINO-WM-sized predictor, 3 seeds, reduced CEM budget for planning. Time one model before
committing to the grid:

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/collect.py --episodes 50                      # small first, to time things
python scripts/encode.py --pool 2 --n-eval 10
python scripts/train.py --k 1 --steps 300 --eval-every 100   # 'sec' in the log / 300 = seconds per step
```

Seconds per step × 20,000 ≈ time per model; the grid is 18 models. Then `bash run_mac.sh`
(delete `data/` first so it regenerates the full dataset).

## Fairness rules built into the code

- All proposed models share architecture, data, steps, batch, optimizer (AdamW 5e-4, clip 1.0, as DINO-WM); only k differs.
- The planner always optimizes all H raw actions; stride k only groups them into H/k chunks. Same CEM budget, replanning interval (8 steps), start/goal pairs and seeds for every condition.
- Strides are compared only at shared depths: multiples of 8 for k ∈ {1, 2, 4, 8}, multiples of 5 for proposed k = 5 vs the DINO-WM baseline, multiples of 40 for all.
- Phase thresholds are fit on training episodes before any model is trained (`data/cache/phase_thresholds.json`); E1 groups errors by the phase of the predicted frame and reports frame counts.
- `train.py` logs validation loss next to a copy-last reference, and a chunk-diversity statistic (RMS nearest-neighbour distance per action dim among training chunks) for each k.

## Decisions to know about

- **History length 1.** A stride-k model sees one frame, matching the proposal's definition. Stock DINO-WM uses 3 history frames; the baseline here also uses 1, so E4 isolates the action conditioning.
- **No proprioception in the latent.** Stock DINO-WM concatenates a 10-d proprio embedding; here the latent is DINOv2 patches only, so the planning cost is purely visual and the probe's end-effector error is not trivial.
- **Contact phases are events, not windows.** The expert's gripper noise makes the gripper twitch while carrying and after release, so Grasp also requires the cube on the table and Place requires the hand at the cube. Fixed after looking at label counts, before any model was trained. At 20 Hz a grasp or release lasts 1-2 frames (pilot: 239 Grasp / 173 Place frames out of 24k), so per-phase results carry their frame counts.
- **Data.** Generated with the same swm env + expert policy family as swm's `cube_single_expert`; `encode.py` also reads swm-format `.h5` files whose columns use `_` instead of `/`.
- **Pilot-only reductions** (2 CPU cores, no GPU): faster software rendering (`--fast-render`: 1024 shadow map, no MSAA), 16×16 patch grid average-pooled to 4×4, predictor depth 3 / 6 heads / MLP 1024 (4.9M params vs 22M), 5k steps, 1-2 seeds, CEM 64 × 5, near goals only. Pilot numbers show the pipeline works end to end; they are not the study's conclusions.

## Status (final, A100 runs complete)

| item | status | scale / result (`results_a100_3/`) |
|---|---|---|
| E1 open-loop accuracy by stride × depth × phase | **done** | 250 episodes (50 held out), 8×8 patches, 22M predictor, 20k steps, 3 seeds; coarser stride wins at every depth and phase (k=8: 0.244 MSE / 3.46 cm vs k=1: 0.486 / 6.52 cm at 40 steps) |
| E4 chunk encoder vs DINO-WM conditioning (k=5) | **done**, null result | 3 seeds, width-controlled (A2): 0.315 vs 0.316 MSE at 40 steps; width variants all within seed spread |
| E2 planning success | **done**, null across strides | 30 pairs × 3 seeds (90 tries/stride) with refit probe cost: 7–11% vs 3% random; simulator oracle solves 23/30 with true cube distance, 2/10 with old costs, 4/10 (8/20) with refit probe cost |
| E3 cost per plan | **done** | scales as H/k as designed: 400 calls / 2.03 s (k=1) down to 50 calls / 0.26 s (k=8) at d=40 on A100 |
| Ablations A1–A4 + cost investigation | **done** | equal-span chained training (A1, 3 seeds), width swap (A2, 3 seeds), residual prediction (A3), action swap + 8×8 probe (A4), cost check, simulator oracle, off-expert probe refit |
| E5 adaptive stride (stretch) | not run | pre-registered rule required H2 and H3 to hold first; neither did |
| Full 16×16 scale-up | optional / future work | scripts ready (`run_a100.sh` optional stages); see Section 10 of `report/final_report.pdf` |

## Failure and error analysis (from the existing prelim / pilot outputs)

`python scripts/analyze_failures.py [--cache data/cache]` regenerates these from saved files.

1. **Planning fails for every model, not for particular strides.** All 6 prelim successes are on the two
   pairs that start 5.6 and 7.4 cm from the goal (a 1.6-3.4 cm nudge inside a 4 cm success radius); there are
   none at ≥ 14 cm. Mean progress toward the goal is ≈ 0 cm for every model (start 14.7 cm → final 11-16 cm)
   against 10.9 cm for expert replay. Pilot: 1 success in 48 planner runs. The 0-40% rates are noise.
2. **Models add drift to a static cube.** In the Reach phase (cube at rest) copy-last has 3.11 cm cube error at
   depth 8 and every model is worse: k=8 3.50, k=1 5.68 (same at depth 40: 4.45 vs 5.04 for the best). A
   model that cannot even preserve what does not move cannot be steered to move it by 4 cm.
3. **k=1's deficit looks like compounding.** The two k=1 seeds agree at depth 1 (MSE 0.147 / 0.148) and diverge
   to 0.710 / 0.472 at depth 40 — the instability grows with the number of recursive calls, in a model trained
   only on ground-truth inputs. This confounds "coarser stride is more accurate" with "fewer chained calls".
4. **The planner had three specification problems** (read from the code, not measured): the cost compared the
   prediction at t+H with a goal 25 steps away; CEM candidates were scored unclipped but executed clipped; and
   pairs starting inside 8 cm were included. All three are fixed (below), so the prelim E2 numbers are not
   comparable to new runs.
5. **Probe resolution does not follow the patch grid.** `probe_features` always pooled to 4×4, so the probe-based
   cube-cm numbers cannot show whether 8×8 patches add contact detail; the latent-MSE evidence for H3 can.
   `--probe-grid 8` removes the limit.
6. **Uncertainty was understated.** `±` was the s.e. over overlapping rollouts from 20 episodes; it is now over
   episodes. Grasp / Place have 3-16 frames per cell, so H3 is untestable at this data size; with 2 seeds an s.d.
   is a rough guide only.

## Changes to the original design

The research question (does stride k change accuracy and planning success), the frozen DINOv2 latents, the
DINO-WM predictor, swm's CEM and the fairness rules are unchanged. Changed:

| change | where | why (evidence above) | default? |
|---|---|---|---|
| Goal offset = planning horizon; cost reads the prediction at the goal's depth | `eval_plan.py`, `stride/cost.py` | cost compared frames up to 15 steps apart (#4) | yes (`--allow-misaligned` restores old) |
| CEM candidates clamped to env bounds before scoring | `stride/cost.py` | scored actions differed from executed actions (#4) | yes |
| Pairs start ≥ 8 cm from goal; random-action null planner; `min_dist_cm` logged | `eval_plan.py` | successes on 5-7 cm starts are not planning (#1) | yes (`--min-start-cm`, `--ckpts random`) |
| Episode-clustered s.e.; Wilson intervals; progress table | `stride/stats.py`, `eval_openloop.py`, `report.py` | #6 | yes |
| Probe grid is an argument | `eval_openloop.py`, `data.py` | #5 | default 4 (unchanged) |
| Residual prediction `z_t + predictor(...)` | `model.py` `--residual` | #2 | **off**; ablation A3, to be adopted for the headline models only if it helps and applied to both architectures |
| Chained-step training loss `--unroll` | `train.py` | #3 | **off**; ablation A1 |
| `--dinowm-emb` | `model.py`, `train.py` | E4 confound (64-d vs 10-d) | **off**; ablation A2 |

## Ablations (A1–A4; run on A100 — results in `results_a100/` and `results_a100_2/`)

- **A1 stride vs compounding:** train each stride on the same SPAN-step chain (`--unroll SPAN/k`). If k=1 catches up, the E1 stride effect is mostly fewer recursive calls.
- **A2 conditioning:** DINO-WM with a 64-d embedding, chunk with a 10-d one, chunk width 32/128 at k=8. Decides whether the E4 null is real or hides a width effect.
- **A3 residual:** with / without, k ∈ {1, 5, 8}, both architectures. Prediction: Reach-phase cube error moves from worse-than-copy-last to at most equal.
- **A4 planning controls:** random-action null, expert replay, aligned goal. Plus `--shuffle-actions` in open loop (do the actions matter?) and `--probe-grid 8`.

## Prelim results (8×8 patches; full tables in `results/summary.md`)

`bash run_prelim.sh` (~1 h on an M-series laptop). Same data scale, predictor and step count as the
CPU pilot below; the one thing changed is the patch grid, 4×4 → 8×8 (`--pool 2`), to test whether
the pilot's pooling was hiding contact detail. 120 episodes (100 train / 20 held out, 24,120
frames), both seeds for all six conditions. `±` is the s.d. over the two training seeds.

**Latent MSE is not comparable to the pilot's.** The targets are 8×8 pooled DINOv2 patches rather
than 4×4, so the same models score higher here by construction; read the ordering and the in-run
`copy_last` / probe-floor references, not the absolute values.

- **E1:** coarser stride gives lower open-loop latent error, monotone from k=1 to k=4, then flat.
  At 40 steps: k=1 0.591 ± 0.169, k=2 0.438 ± 0.044, k=4 0.405 ± 0.002, k=5 0.345 ± 0.013,
  k=8 0.364 ± 0.070; copy-last 1.458. k = 4, 5, 8 are within seed noise of each other, and k=4 and
  k=8 are identical at depth 8 (0.229 vs 0.230). Compounding dominates, and the benefit saturates
  near k=4.
- **H3 still not supported, and 4×4 pooling was not the reason.** At depth 8, k=8 beats k=1 in both
  contact phases: Grasp 0.221 vs 0.284, Place 0.198 vs 0.278. The null survives the finer grid.
  Frame counts remain the limit (16 Grasp / 13 Place at depth 8), so this is consistent with the
  pilot rather than a settled result.
- **E4:** chunk encoder vs DINO-WM conditioning at k=5 is indistinguishable at every depth —
  0.209 vs 0.213 (5), 0.239 vs 0.240 (10), 0.281 vs 0.281 (20), 0.345 vs 0.355 (40), against seed
  s.d. of ±0.013 and ±0.011. Same answer as the pilot, now with both seeds on all conditions.
- **Probe:** positions survive, orientation does not. End-effector 4.3-7.5 cm at 40 steps (floor
  1.10 cm), cube 5.1-10.6 cm (floor 2.54 cm), yaw ≈ 43° against a 6.1° floor, i.e. chance.
- **E2/E3:** (pre-fix planner: goal 25 steps away, H = 40, unclipped candidates, easy pairs included) with CEM 100 × 10 at offset 25, success over 5 start/goal pairs is 2/5 for the DINO-WM
  baseline, 1/5 for k = 1, 2, 4, 8 and 0/5 for k=5; expert replay reaches 4/5, so env resets and the
  success check work. **Five pairs cannot separate these models** — the spread is what 5 Bernoulli
  draws look like, and every success is on a pair that starts within 8 cm (see Failure analysis). Cost per plan scales cleanly with H/k: 400 model calls / 9.34 s for k=1 down to
  50 calls / 1.15 s for k=8.

## Pilot results (CPU scale; full tables in `results_cpu_pilot/`)

120 episodes (100 train / 20 held out, 24,120 frames), seeds 0 and 1 for k = 1, 5, 8 and the DINO-WM baseline, seed 0 for k = 2, 4.

- **E1:** at every shared depth, coarser stride gives lower open-loop latent error. At 40 steps: k=1 0.35 / 0.46 (seed 0 / 1), k=2 0.28, k=4 0.24, k=5 0.24 / 0.21, k=8 0.20 / 0.23; copying the last frame gives 0.94. Per model call k=1 is the most accurate, so compounding dominates. k = 4, 5, 8 are within seed noise of each other.
- **H3 not supported yet:** in Grasp and Place frames, k=8 is no worse than k=1 at matched depth (8 steps: Grasp latent MSE 0.129 vs 0.178, Place 0.130 vs 0.177). Few contact frames (39 Grasp / 46 Place at depth 8) and 4×4 pooling may hide contact detail; recheck at 16×16.
- **Probe:** predicted latents keep positions (end-effector 4-11 cm at 40 steps; floor 1.1 cm) but lose orientation (yaw error ≈ chance), as LeWM reports for long predictions.
- **E4:** chunk encoder vs DINO-WM conditioning at k=5 is within seed noise (40 steps: 0.236 vs 0.275 on seed 0, 0.213 vs 0.212 on seed 1).
- **E2/E3:** with the CPU budget (CEM 64 × 5), planning reaches 1 of 8 non-trivial near goals for k=8 and 0 of 8 for every other model, so E2 needs the GPU budget. Replaying the logged actions from the same start states reaches 7 of 8 (the miss is a drop-and-regrasp that does not reproduce exactly from qpos/qvel), so env resets and the success check work. Cost per plan scales with H/k: 200 model calls for k=1 vs 25 for k=8 (8.9 s vs 1.1 s on CPU).

## Training · final k-step MSE (train = mean of last 500 steps; val = held-out episodes)
| model | seed | train | val | copy-last on same val pairs | chunk diversity (RMS NN dist / dim) |
|---|---|---|---|---|---|
| chunk_k1 | 0 | 0.1634 | 0.1487 | 0.2560 | 0.125 |
| chunk_k1 | 1 | 0.1624 | 0.1498 | 0.2560 | 0.126 |
| chunk_k2 | 0 | 0.1925 | 0.1716 | 0.4266 | 0.212 |
| chunk_k2 | 1 | 0.1911 | 0.1712 | 0.4266 | 0.216 |
| chunk_k4 | 0 | 0.2257 | 0.2011 | 0.7391 | 0.306 |
| chunk_k4 | 1 | 0.2256 | 0.2009 | 0.7391 | 0.310 |
| chunk_k5 | 0 | 0.2365 | 0.2115 | 0.8507 | 0.342 |
| chunk_k5 | 1 | 0.2365 | 0.2099 | 0.8507 | 0.344 |
| chunk_k8 | 0 | 0.2564 | 0.2282 | 1.0737 | 0.418 |
| chunk_k8 | 1 | 0.2582 | 0.2328 | 1.0737 | 0.421 |
| dinowm_k5 | 0 | 0.2468 | 0.2141 | 0.8507 | 0.342 |
| dinowm_k5 | 1 | 0.2442 | 0.2147 | 0.8507 | 0.344 |

## E1 · open-loop latent MSE by rollout depth (env steps), all phases
± = s.e. over prediction samples (one seed); † = s.d. over training seeds

| label | 8 | 16 | 24 | 32 | 40 |
| --- | --- | --- | --- | --- | --- |
| chunk k=1 | 0.3015 ± 0.0134† | 0.4006 ± 0.0572† | 0.4775 ± 0.1002† | 0.5404 ± 0.1383† | 0.5911 ± 0.1685† |
| chunk k=2 | 0.2471 ± 0.0051† | 0.3103 ± 0.0176† | 0.3586 ± 0.0302† | 0.4000 ± 0.0388† | 0.4377 ± 0.0443† |
| chunk k=4 | 0.2292 ± 0.0004† | 0.2778 ± 0.0046† | 0.3215 ± 0.0048† | 0.3640 ± 0.0024† | 0.4047 ± 0.0016† |
| chunk k=5 | — | — | — | — | 0.3450 ± 0.0134† |
| chunk k=8 | 0.2295 ± 0.0029† | 0.2620 ± 0.0150† | 0.2945 ± 0.0320† | 0.3297 ± 0.0505† | 0.3642 ± 0.0699† |
| DINO-WM k=5 | — | — | — | — | 0.3550 ± 0.0105† |
| copy_last | 1.0516 ± 0.0108 | 1.3080 ± 0.0132 | 1.4281 ± 0.0134 | 1.4885 ± 0.0129 | 1.4579 ± 0.0134 |

## E1 · probe-decoded error at depth 40 (cube / end-effector position, cm)
| model | calls | latent MSE | cos dist | cube cm | cube deg | EE cm | EE deg | grip |
|---|---|---|---|---|---|---|---|---|
| chunk k=1 | 40 | 0.5911 ± 0.1685† | 0.0690 ± 0.0198† | 10.64 ± 1.02† | 22.4 ± 0.5† | 7.50 ± 1.68† | 42.9 ± 2.2† | 0.105 ± 0.003† |
| chunk k=2 | 20 | 0.4377 ± 0.0443† | 0.0516 ± 0.0055† | 7.25 ± 1.21† | 22.2 ± 0.3† | 6.20 ± 1.01† | 43.1 ± 4.0† | 0.084 ± 0.015† |
| chunk k=4 | 10 | 0.4047 ± 0.0016† | 0.0479 ± 0.0001† | 6.71 ± 0.66† | 20.1 ± 0.5† | 5.70 ± 1.38† | 43.7 ± 1.0† | 0.067 ± 0.002† |
| chunk k=5 | 8 | 0.3450 ± 0.0134† | 0.0409 ± 0.0017† | 6.00 ± 0.72† | 19.7 ± 2.0† | 4.31 ± 0.36† | 43.8 ± 0.3† | 0.078 ± 0.010† |
| chunk k=8 | 5 | 0.3642 ± 0.0699† | 0.0430 ± 0.0082† | 5.05 ± 0.38† | 19.0 ± 0.7† | 5.39 ± 1.17† | 43.3 ± 0.9† | 0.070 ± 0.004† |
| DINO-WM k=5 | 8 | 0.3550 ± 0.0105† | 0.0419 ± 0.0012† | 6.57 ± 1.60† | 20.8 ± 0.0† | 4.77 ± 1.11† | 45.1 ± 0.7† | 0.087 ± 0.023† |
| copy_last | 0 | 1.4579 ± 0.0134 | 0.1645 ± 0.0015 | 8.06 ± 0.25 | 9.7 ± 0.3 | 24.11 ± 0.29 | 40.9 ± 0.7 | 0.160 ± 0.005 |
| probe floor (true latents) | – | – | – | 2.54 | 6.9 | 1.10 | 6.1 | 0.064 |

## E1 · cube position error (cm) by phase of the predicted frame, depth 8
| label | reach | grasp | transport | place |
| --- | --- | --- | --- | --- |
| chunk k=1 | 5.68 ± 0.03† | 3.83 ± 1.00† | 6.32 ± 0.64† | 5.27 ± 2.14† |
| chunk k=2 | 4.52 ± 0.24† | 3.08 ± 0.12† | 5.65 ± 0.60† | 4.41 ± 1.26† |
| chunk k=4 | 3.99 ± 0.01† | 2.69 ± 0.48† | 5.06 ± 0.50† | 4.08 ± 0.67† |
| chunk k=8 | 3.50 ± 0.03† | 2.36 ± 0.06† | 4.47 ± 0.05† | 3.27 ± 0.57† |
| copy_last | 3.11 ± 0.13 | 4.32 ± 1.01 | 11.33 ± 0.29 | 9.44 ± 1.53 |
| probe_floor | 2.50 ± 0.03 | 2.07 ± 0.16 | 2.66 ± 0.06 | 2.18 ± 0.20 |

## E1 · latent MSE by phase, depth 8  (frames: reach n=575, grasp n=16, transport n=283, place n=13)
| label | reach | grasp | transport | place |
| --- | --- | --- | --- | --- |
| chunk k=1 | 0.3036 ± 0.0058† | 0.2841 ± 0.0065† | 0.2740 ± 0.0132† | 0.2777 ± 0.0223† |
| chunk k=2 | 0.2532 ± 0.0014† | 0.2318 ± 0.0035† | 0.2243 ± 0.0103† | 0.2231 ± 0.0014† |
| chunk k=4 | 0.2381 ± 0.0019† | 0.2227 ± 0.0064† | 0.2060 ± 0.0022† | 0.2045 ± 0.0003† |
| chunk k=8 | 0.2345 ± 0.0013† | 0.2211 ± 0.0058† | 0.2074 ± 0.0004† | 0.1977 ± 0.0035† |
| copy_last | 1.0831 ± 0.0181 | 0.8601 ± 0.0675 | 0.8739 ± 0.0237 | 0.6621 ± 0.0805 |

## E1 · cube position error (cm) by phase of the predicted frame, depth 40
| label | reach | grasp | transport | place |
| --- | --- | --- | --- | --- |
| chunk k=1 | 10.98 ± 1.26† | 8.36 ± 1.09† | 8.62 ± 1.16† | 9.44 ± 1.24† |
| chunk k=2 | 7.38 ± 1.61† | 5.12 ± 1.13† | 6.50 ± 2.02† | 5.88 ± 0.86† |
| chunk k=4 | 6.57 ± 0.23† | 5.79 ± 2.34† | 6.47 ± 1.35† | 6.08 ± 1.49† |
| chunk k=5 | 6.04 ± 0.49† | 5.49 ± 2.58† | 5.91 ± 1.41† | 5.62 ± 2.72† |
| chunk k=8 | 5.04 ± 0.48† | 4.36 ± 0.40† | 5.64 ± 0.51† | 4.67 ± 0.53† |
| copy_last | 4.45 ± 0.23 | 18.36 ± 4.65 | 22.99 ± 1.21 | 27.84 ± 3.66 |
| probe_floor | 2.50 ± 0.03 | 2.07 ± 0.16 | 2.66 ± 0.06 | 2.18 ± 0.20 |

## E1 · latent MSE by phase, depth 40  (frames: reach n=643, grasp n=3, transport n=105, place n=10)
| label | reach | grasp | transport | place |
| --- | --- | --- | --- | --- |
| chunk k=1 | 0.5828 ± 0.1340† | 0.4825 ± 0.1229† | 0.4615 ± 0.1501† | 0.5554 ± 0.1429† |
| chunk k=2 | 0.4352 ± 0.0217† | 0.3096 ± 0.0279† | 0.4030 ± 0.1077† | 0.3143 ± 0.0329† |
| chunk k=4 | 0.4016 ± 0.0036† | 0.3277 ± 0.0180† | 0.3730 ± 0.0355† | 0.3078 ± 0.0185† |
| chunk k=5 | 0.3417 ± 0.0239† | 0.3136 ± 0.0594† | 0.3176 ± 0.0018† | 0.3301 ± 0.1319† |
| chunk k=8 | 0.3727 ± 0.0723† | 0.2466 ± 0.0028† | 0.2822 ± 0.0050† | 0.2544 ± 0.0107† |
| copy_last | 1.4337 ± 0.0201 | 1.4709 ± 0.3456 | 1.4622 ± 0.0682 | 1.9750 ± 0.2199 |

## E4 · DINO-WM conditioning vs chunk encoder, k=5 (latent MSE)
| label | 5 | 10 | 20 | 40 |
| --- | --- | --- | --- | --- |
| chunk k=5 | 0.2092 ± 0.0008† | 0.2392 ± 0.0027† | 0.2814 ± 0.0012† | 0.3450 ± 0.0134† |
| DINO-WM k=5 | 0.2134 ± 0.0006† | 0.2399 ± 0.0022† | 0.2811 ± 0.0028† | 0.3550 ± 0.0105† |

## E2 · planning success rate by goal offset (env steps)
| model | d=25 |
|---|---|
| DINO-WM k=5 | 40% (5) |
| chunk k=1 | 20% (5) |
| chunk k=2 | 20% (5) |
| chunk k=4 | 20% (5) |
| chunk k=5 | 0% (5) |
| chunk k=8 | 20% (5) |
| expert replay (pipeline check) | 80% (5) |

## E3 · cost per plan (same CEM budget, horizon and replanning for all)
| model | model calls / plan | sec / plan |
|---|---|---|
| chunk k=1 | 400 | 9.34 |
| chunk k=2 | 200 | 4.68 |
| chunk k=4 | 100 | 2.34 |
| chunk k=5 | 80 | 1.98 |
| chunk k=8 | 50 | 1.15 |
| DINO-WM k=5 | 80 | 1.86 |



## Historical note: GPU plan written after the prelim

The A100 runs above (`results_a100/`, `results_a100_2/`, `results_a100_3/`) completed steps 0 and 3 below at 8×8 patches and 250 episodes (see the top of this README and `report/final_report.pdf` for the final results and future directions). Remaining scale-up items (16×16 patches, full OGBench dataset, full CEM budget, training world models on off-expert data) are left as future work.

0. ~~Before any GPU time: run `bash run_ablations.sh` at prelim scale (A1-A4), then `python scripts/analyze_failures.py --cache data/cache`.~~ *(Completed on A100 in `results_a100/` and `results_a100_2/`: residual prediction hurt everywhere; cost check showed latent MSE tracks the arm; refit probe helped oracle planning but not the learned models.)*
1. Encode at full resolution (`--pool 1`) on the LeWM cube data or ~1000 collected episodes; train with the DINO-WM-sized defaults for longer, 3 seeds each.
2. E1 at H = 80; E2 with swm's CEM budget (300 × 30) at H = 40 and 80, near / mid / far = 25 / 50 / 100 steps.
3. Open checks: does the H3 null hold at 16×16 patches; train world models on off-expert data and revisit E2 / E5 once planning works.
