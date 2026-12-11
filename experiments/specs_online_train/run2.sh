#!/bin/bash
# Run 2: trainer alone on 1 GPU with synthetic batches (no vLLM), using the published Qwen3-8B DFlash2 recipe.
# Usage: run2.sh <out_dir> (GPU from chg).
set -euo pipefail
source "$(dirname "$0")/env.sh"
D=$1
start_gpu_monitor "$D/gpu.csv"
cd "$SPEC_DIR"
"$SPEC_PY" scripts/benchmark.py run --synthetic --warmup-steps 5 --measured-steps 20 --output "$D/bench.json" -- \
  "${TRAIN_RECIPE[@]}" --data-path "$DATA" --save-path "$D/ckpt" > "$D/bench.log" 2>&1
log_elapsed DONE
