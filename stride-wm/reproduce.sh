#!/usr/bin/env bash
# End-to-end reproduction script for "Prediction Stride in Latent World Models".
# Runs setup checks, data collection, 8x8 DINOv2 encoding, model training (E1/E4 + A1),
# open-loop & compounding evaluation, visual cost fitting, closed-loop CEM planning (E2/E3),
# simulator-oracle diagnostics, off-expert MLP probe refit, and final report tables/figures.
#
# Usage (from stride-wm/ or repo root):
#   bash stride-wm/reproduce.sh             # Full study matching the report (recommended on 1x GPU)
#   MODE=quick bash stride-wm/reproduce.sh  # Fast ~15 min end-to-end verification on laptop/CPU
#   DRY_RUN=1 bash stride-wm/reproduce.sh   # Print every command without executing
#
# All outputs go to results_repro/ and runs_repro/ (never overwrites committed results_a100_3/).
# Completed datasets, caches, checkpoints, and planning rows are skipped automatically on resume.
set -euo pipefail
cd "$(dirname "$0")"

MODE=${MODE:-full}
DRY_RUN=${DRY_RUN:-0}

if [ "$MODE" = "quick" ]; then
  EPISODES=${EPISODES:-60}
  N_EVAL=${N_EVAL:-10}
  STEPS=${STEPS:-500}
  SEEDS=${SEEDS:-"0"}
  PAIRS=${PAIRS:-5}
  ZPAIRS=${ZPAIRS:-5}
  ZPAIRS_REFIT=${ZPAIRS_REFIT:-5}
  SAMPLES=${SAMPLES:-32}
  ITERS=${ITERS:-5}
  TOPK=${TOPK:-5}
  RSTARTS=${RSTARTS:-200}
  REVAL=${REVAL:-50}
  MLP_EPOCHS=${MLP_EPOCHS:-5}
  DATA_DIR=${DATA_DIR:-data_quick}
  RUNS=${RUNS:-runs_quick}
  OUT=${OUT:-results_quick}
else
  EPISODES=${EPISODES:-250}
  N_EVAL=${N_EVAL:-50}
  STEPS=${STEPS:-20000}
  SEEDS=${SEEDS:-"0 1 2"}
  PAIRS=${PAIRS:-30}
  ZPAIRS=${ZPAIRS:-10}
  ZPAIRS_REFIT=${ZPAIRS_REFIT:-20}
  SAMPLES=${SAMPLES:-100}
  ITERS=${ITERS:-10}
  TOPK=${TOPK:-10}
  RSTARTS=${RSTARTS:-3000}
  REVAL=${REVAL:-600}
  MLP_EPOCHS=${MLP_EPOCHS:-30}
  DATA_DIR=${DATA_DIR:-data}
  RUNS=${RUNS:-runs_repro}
  OUT=${OUT:-results_repro}
fi

H5="$DATA_DIR/cube_single.h5"
CACHE="$DATA_DIR/cache"
RAND_CACHE="$DATA_DIR/cache_rand"

# Pick virtualenv Python automatically if present
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  PY="python3"
fi

export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
[ "$(uname)" = "Darwin" ] && export PYTORCH_ENABLE_MPS_FALLBACK=1

# Headless MuJoCo rendering on Linux
if [ "$(uname)" = "Linux" ]; then
  if [ "$DRY_RUN" != "1" ] && [ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ] \
     && ! ls /usr/share/glvnd/egl_vendor.d/*nvidia* /etc/glvnd/egl_vendor.d/*nvidia* >/dev/null 2>&1; then
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$HOME/nvidia_egl.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$HOME/nvidia_egl.json"
  fi
  export MUJOCO_GL=${MUJOCO_GL:-egl}
fi

# Auto-detect CUDA for TF32 and encoding device (encode on CPU on macOS to avoid MPS avg_pool2d bug)
HAS_CUDA=$("$PY" -c "import torch; print(1 if torch.cuda.is_available() else 0)" 2>/dev/null || echo 0)
TF32=${TF32:-$HAS_CUDA}
TF32_ARG=""
[ "$TF32" = "1" ] && TF32_ARG="--tf32"

if [ "$(uname)" = "Darwin" ]; then
  ENCODE_DEVICE=${ENCODE_DEVICE:-cpu}
else
  ENCODE_DEVICE=${ENCODE_DEVICE:-$([ "$HAS_CUDA" = "1" ] && echo cuda || echo cpu)}
fi

T_START=$(date +%s)
step() {
  echo ""
  echo "======================================================================"
  echo "[+$(( ($(date +%s) - T_START) / 60 )) min] $*"
  echo "======================================================================"
}
run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

[ "$DRY_RUN" != "1" ] && mkdir -p "$DATA_DIR" "$RUNS" "$OUT"
echo "reproduce.sh | mode=$MODE | python=$PY | cuda=$HAS_CUDA | tf32=$TF32 | encode_device=$ENCODE_DEVICE"
echo "settings: episodes=$EPISODES (eval=$N_EVAL) steps=$STEPS seeds=\"$SEEDS\" pairs=$PAIRS out=$OUT"

# ---- Step 1: Environment and unit tests ----
step "Step 1/6: Verify environment and run unit tests"
run "$PY" -c "import torch, stable_worldmodel, mujoco; print('imports ok | torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
run "$PY" -m pytest -q tests

# ---- Step 2: Data collection and 8x8 DINOv2 latent encoding ----
step "Step 2/6: Collect episodes and encode 8x8 DINOv2 latents"
if [ ! -f "$H5" ]; then
  run rm -rf "$DATA_DIR/collect_tmp"
  run "$PY" scripts/collect.py --episodes "$EPISODES" --steps 200 --out "$DATA_DIR/collect_tmp/cube_single.h5"
  run mv "$DATA_DIR/collect_tmp/cube_single.h5" "$H5"
else
  echo "skip collection: $H5 exists"
fi

if [ ! -f "$CACHE/encoder.json" ]; then
  run "$PY" scripts/encode.py --h5 "$H5" --out "$CACHE" --pool 2 --n-eval "$N_EVAL" --device "$ENCODE_DEVICE"
else
  echo "skip encoding: $CACHE/encoder.json exists"
fi
run "$PY" scripts/check_cache.py --cache8 "$CACHE"

# ---- Step 3: Train headline models (E1/E4) and equal-span ablation (A1) ----
step "Step 3/6: Train stride models (k=1,2,4,5,8), DINO-WM k=5 baseline, and A1 chained models"
train_if_missing() {
  local ckpt="$RUNS/$1.pt"
  shift
  if [ -f "$ckpt" ]; then
    echo "skip $ckpt (exists)"
    return
  fi
  run "$PY" scripts/train.py --cache "$CACHE" --steps "$STEPS" --out "$RUNS" $TF32_ARG "$@"
}

HEADLINE_CKPTS=()
PLAN_CKPTS_S0=()
PLAN_CKPTS_1248=()
ALL_CKPTS=()

for s in $SEEDS; do
  for k in 1 2 4 5 8; do
    train_if_missing "chunk_k${k}_s${s}" --arch chunk --k "$k" --seed "$s"
    HEADLINE_CKPTS+=("$RUNS/chunk_k${k}_s${s}.pt")
    ALL_CKPTS+=("$RUNS/chunk_k${k}_s${s}.pt")
    [ "$s" = "0" ] && PLAN_CKPTS_S0+=("$RUNS/chunk_k${k}_s0.pt")
    if [ "$k" != "5" ]; then
      PLAN_CKPTS_1248+=("$RUNS/chunk_k${k}_s${s}.pt")
    fi
  done
  train_if_missing "dinowm_k5_s${s}" --arch dinowm --k 5 --seed "$s"
  HEADLINE_CKPTS+=("$RUNS/dinowm_k5_s${s}.pt")
  ALL_CKPTS+=("$RUNS/dinowm_k5_s${s}.pt")
  [ "$s" = "0" ] && PLAN_CKPTS_S0+=("$RUNS/dinowm_k5_s0.pt")
done

# Equal-span 16-step chained training ablation (A1)
for s in $SEEDS; do
  for k in 1 2 4 8; do
    u=$((16 / k))
    train_if_missing "chunk_k${k}-u${u}_s${s}" --arch chunk --k "$k" --seed "$s" --unroll "$u"
    ALL_CKPTS+=("$RUNS/chunk_k${k}-u${u}_s${s}.pt")
  done
done

# ---- Step 4: Open-loop evaluation and error-compounding decomposition ----
step "Step 4/6: Evaluate open-loop accuracy (E1/E4) and fresh vs. carried-in error (A1)"
run "$PY" scripts/eval_openloop.py \
  --cache "$CACHE" --ckpts "${ALL_CKPTS[@]}" --horizon 40 --every 2 --batch 64 \
  $TF32_ARG --out "$OUT/openloop.csv"

run "$PY" scripts/eval_compounding.py \
  --cache "$CACHE" --ckpts "${HEADLINE_CKPTS[@]}" --horizon 40 --every 8 --batch 64 \
  --openloop "$OUT/openloop.csv" $TF32_ARG --out "$OUT/compounding.csv"

# ---- Step 5: Closed-loop planning, simulator oracle, and off-expert probe refit ----
step "Step 5/6: Fit visual costs, run CEM planning, simulator oracle, and off-expert MLP probe refit"
run "$PY" scripts/fit_cost.py --cache "$CACHE" --out "$OUT/cost_check.md"

PLAN_COMMON=(--cache "$CACHE" --horizon 40 --replan 8 --samples "$SAMPLES" --iters "$ITERS" --topk "$TOPK" --out "$OUT/plan.jsonl")

# 5a. Latent MSE cost + expert replay + random actions
run "$PY" scripts/eval_plan.py "${PLAN_COMMON[@]}" --pairs "$PAIRS" --cost latent $TF32_ARG \
  --ckpts replay random "${PLAN_CKPTS_S0[@]}"

# 5b. Original expert-fit probe cost across seeds
run "$PY" scripts/eval_plan.py "${PLAN_COMMON[@]}" --pairs "$PAIRS" --cost probe_cube $TF32_ARG \
  --ckpts "${PLAN_CKPTS_1248[@]}"

# 5c. Simulator-as-model CEM oracle (true cube distance, then original visual costs)
run "$PY" scripts/eval_oracle.py "${PLAN_COMMON[@]}" --pairs "$PAIRS" --cost true_cube
for c in latent probe_cube; do
  run "$PY" scripts/eval_oracle.py "${PLAN_COMMON[@]}" --pairs "$ZPAIRS" --cost "$c"
done

# 5d. Collect off-expert frames, refit 8x8 MLP cube probe, and replan oracle + learned models
if [ ! -f "$RAND_CACHE/meta.npz" ]; then
  run "$PY" scripts/collect_rand.py --cache "$CACHE" --out "$RAND_CACHE" \
    --starts "$RSTARTS" --eval-starts "$REVAL" --device "$ENCODE_DEVICE"
else
  echo "skip off-expert collection: $RAND_CACHE/meta.npz exists"
fi

run "$PY" scripts/fit_probe_rand.py --cache "$CACHE" --rand "$RAND_CACHE" \
  --mlp-epochs "$MLP_EPOCHS" --out "$OUT/cost_rand_check.md"

run "$PY" scripts/eval_oracle.py "${PLAN_COMMON[@]}" --pairs "$ZPAIRS_REFIT" --cost probe_cube_rand
run "$PY" scripts/eval_plan.py "${PLAN_COMMON[@]}" --pairs "$PAIRS" --cost probe_cube_rand $TF32_ARG \
  --ckpts "${PLAN_CKPTS_1248[@]}"

# ---- Step 6: Generate final tables, figures, and failure analysis ----
step "Step 6/6: Generate summary tables, plots, and failure analysis"
run "$PY" scripts/report.py --openloop "$OUT/openloop.csv" --plan "$OUT/plan.jsonl" --runs "$RUNS" --out "$OUT"
run "$PY" scripts/analyze_failures.py --openloop "$OUT/openloop.csv" --plan "$OUT/plan.jsonl" --cache "$CACHE" \
  --out "$OUT/failure_analysis.md"

echo ""
echo "Done! Outputs written to: stride-wm/$OUT/"
echo "  - $OUT/summary.md            (E1-E4 open-loop, phase, and planning tables)"
echo "  - $OUT/compounding.md        (fresh vs. carried-in error + A1 equal-span table)"
echo "  - $OUT/cost_check.md         (offline visual cost correlations)"
echo "  - $OUT/cost_rand_check.md    (expert vs. off-expert probe refit evaluation)"
echo "  - $OUT/failure_analysis.md   (error and failure diagnostics)"
echo "  - $OUT/fig_e1_e4_depth.png & $OUT/fig_e1_phase.png"
