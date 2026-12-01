# Prediction Stride in Latent World Models

Code for our NYU Machine Learning final project (Ujwala Nettam, Sridatta Grandhi, Satvik Boppudi).  
Full report: [`stride-wm/report/final_report.pdf`](stride-wm/report/final_report.pdf)

---

## Requirements

- macOS (Apple Silicon or Intel) or Linux
- Python **3.11 or 3.12** (avoid 3.13; `labmaze` has no 3.13 wheel)
- Around 12 GB free disk space for full episodes, DINOv2 latent cache, and checkpoints
- A CUDA GPU (e.g., A100) is recommended for the full 3-seed run; Apple MPS and CPU are also supported
- Network access on first run to install packages and download `facebook/dinov2-small` (about 90 MB)

---

## Setup

```bash
git clone https://github.com/ujwalanettam15/stride_wm_repo.git
cd stride_wm_repo/stride-wm

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the Full Experiment (One Command)

```bash
bash reproduce.sh
```

That single script runs the complete pipeline end-to-end and writes all tables, logs, and figures to `stride-wm/results_repro/` (without overwriting our committed results in `stride-wm/results_a100_3/`):

1. **Verify setup:** checks `torch`, `stable_worldmodel`, `mujoco`, and runs all 40 unit tests (`pytest`).
2. **Collect & encode data:** generates 250 single-cube pick-and-place episodes (200 train / 50 held out), encodes 8x8 pooled DINOv2 ViT-S/14 latents, and runs the cache integrity guard (`check_cache.py`).
3. **Train models:** trains chunk-encoded strides `k in {1, 2, 4, 5, 8}` and the DINO-WM `k = 5` baseline across 3 seeds (20,000 steps each), plus the equal-span 16-step chained training ablation (A1).
4. **Open-loop & compounding evaluation:** runs 40-step open-loop accuracy by depth and task phase (`eval_openloop.py`) and fresh vs. carried-in error decomposition (`eval_compounding.py`).
5. **Closed-loop planning & diagnostics:** fits visual costs (`fit_cost.py`), runs CEM planning with latent MSE and probe costs alongside `replay` and `random` controls (`eval_plan.py`), runs the simulator-as-model CEM oracle (`eval_oracle.py`), collects 18,000 off-expert frames (`collect_rand.py`), refits the 8x8 MLP cube probe (`fit_probe_rand.py`), and replans both oracle and learned models with the refit cost.
6. **Generate tables & figures:** builds `summary.md`, `compounding.md`, `cost_check.md`, `cost_rand_check.md`, `failure_analysis.md`, `fig_e1_e4_depth.png`, and `fig_e1_phase.png`.

### Useful Options

```bash
# Fast end-to-end verification on a laptop/CPU (~15 min: 60 episodes, 500 steps, seed 0, 5 pairs)
MODE=quick bash reproduce.sh

# Preview every command before running
DRY_RUN=1 bash reproduce.sh
```

`reproduce.sh` skips completed datasets, caches, checkpoints, and planning pairs automatically, so an interrupted run resumes where it left off.

---

## Expected Results

With fixed seeds (allowing minor GPU nondeterminism), `results_repro/summary.md`, `compounding.md`, and `cost_rand_check.md` should match our committed A100 outputs in [`stride-wm/results_a100_3/`](stride-wm/results_a100_3/):

- **Open-loop error at 40 steps (3 seeds):** latent MSE drops from about 0.49 (`k = 1`) to 0.24 (`k = 8`), and probe-decoded cube error drops from about 6.5 cm to 3.5 cm (probe floor: 2.37 cm). Our `k = 5` chunk encoder matches DINO-WM `k = 5` at about 0.32 MSE.
- **Error compounding (A1):** fresh single-call error rises slightly (0.12 to 0.15), carried-in error share drops from about 76% (`k = 1`) to 37% (`k = 8`), and 16-step chained training halves the cross-stride spread while `k = 8` stays best (about 0.22 MSE).
- **Contact phases (depth 8):** `k = 8` beats `k = 1` in both Grasp (about 1.9 vs. 2.7 cm) and Place (about 2.0 vs. 3.1 cm).
- **Closed-loop planning (d = 40):** expert replay around 87%, random actions around 3%, simulator oracle with true cube distance around 77% (23/30), simulator oracle with original visual costs around 20% (2/10), simulator oracle with the refit 8x8 MLP probe around 40% (8/20), and all learned strides around 7 to 11%.

For full cluster logs, Slurm submission scripts (`run_a100*.sh`), and engineering notes, see [`stride-wm/README.md`](stride-wm/README.md).
