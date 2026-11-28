#!/usr/bin/env bash
# Full Apple-silicon run: run_mac.sh line for line, with two forced changes and one safety guard.
#   1. EPISODES=250 instead of 500: 500 needs ~20 GB, this Mac had ~15 GB free (200 train / 50 held out).
#   2. Outputs go to results_mac/ so the committed prelim results/ stay untouched
#      (eval_plan.py appends, so writing to results/plan.jsonl would mix logs).
#   Guard: a model whose checkpoint already exists is skipped, so a crash or reboot can resume.
# Also needs torch 2.7.1: torch 2.15 crashes on MPS under macOS 14 (missing arrayViewWithShape:strides:).
# Launched detached (screen + caffeinate); log: logs/run_mac_250.log
set -euo pipefail
cd /Users/sridattagrandhi/Documents/stride_wm_repo/stride-wm
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONWARNINGS=ignore
EPISODES=250
STEPS=20000
SEEDS="0 1 2"
OUT=results_mac
mkdir -p "$OUT"
stamp() { echo "== $(date '+%Y-%m-%d %H:%M:%S') $*  [free disk: $(df -h . | awk 'NR==2{print $4}')]"; }

stamp start; python -c "import torch; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
[ -f data/cube_single.h5 ] || { stamp collect; python scripts/collect.py --out data/cube_single.h5 --episodes "$EPISODES" --steps 200; }
# --device cpu: on torch 2.7.1 / macOS 14, F.avg_pool2d on MPS returns wrong values for the non-contiguous
# view encode() passes it (--pool 2), giving latents ~3 MSE away from the CPU reference. Training and eval on
# MPS were checked against CPU (forward, grads, rollouts, CEM batches: ~1e-13) and are unaffected.
[ -f data/cache/z.npy ]    || { stamp encode;  python scripts/encode.py --h5 data/cube_single.h5 --out data/cache --pool 2 --n-eval 50 --device cpu; }
stamp check-latents; python - <<'PY'
import sys, numpy as np
sys.path.insert(0, '.')
from stride.data import Cache
c = Cache('data/cache', mmap=True)
s = np.sort(np.random.default_rng(0).choice(c.starts('eval', 1), 2048, replace=False))
m = float(((c.z[s].astype(np.float32) - c.z[s + 1].astype(np.float32)) ** 2).mean())
print(f'copy-last MSE k=1 on held-out pairs: {m:.3f} (prelim 0.256; the corrupted MPS-pooled cache gave 0.93)')
sys.exit(0 if m < 0.5 else 'latents look corrupted (copy-last k=1 >= 0.5): stopping before training')
PY
stamp tests; python -m pytest -q tests

train() {  # $1 = checkpoint name, rest = train.py args
  local name=$1; shift
  if [ -f "runs/$name.pt" ]; then stamp "skip $name (exists)"; return; fi
  if [ "$(df -k . | awk 'NR==2{print $4}')" -lt 1500000 ]; then stamp "STOP: under 1.5 GB free before $name"; exit 1; fi
  stamp "train $name"; python scripts/train.py "$@" --steps "$STEPS"
}
for s in $SEEDS; do
  train "dinowm_k5_s$s" --arch dinowm --k 5 --seed "$s"
  for k in 1 2 4 5 8; do train "chunk_k${k}_s$s" --arch chunk --k "$k" --seed "$s"; done
done

# --batch 64 (default 256): at 256 a k=1 rollout peaks ~6 GB per batch and the process hit 13 GB, which ran
# this 16 GB Mac out of memory (watchdog kernel panic, 2026-11-08 23:35). Samples are scored independently,
# so the batch size does not change the results.
stamp openloop; python scripts/eval_openloop.py --ckpts runs/*.pt --horizon 80 --every 2 --batch 64 --out "$OUT/openloop.csv"
# planning: seed 0, reduced CEM budget, goal offset = horizon; 'random' is the null planner each rate must beat
stamp plan; python scripts/eval_plan.py --ckpts replay random runs/*_s0.pt --horizon 40 --pairs 10 \
  --samples 100 --iters 10 --topk 10 --out "$OUT/plan.jsonl"
stamp report; python scripts/report.py --openloop "$OUT/openloop.csv" --plan "$OUT/plan.jsonl" --runs runs --out "$OUT"
stamp failures; python scripts/analyze_failures.py --openloop "$OUT/openloop.csv" --plan "$OUT/plan.jsonl" \
  --cache data/cache --out "$OUT/failure_analysis.md"
stamp DONE
