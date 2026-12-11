#!/bin/bash
# Run 6: trainer loading ceiling on 1 GPU. Pre-generate hidden states for 800 samples to /dev/shm, stop vLLM,
# then train offline from those files (no producer), so the trainer only waits on its own loading path.
# Usage: run6.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8841
DATA6=$ROOT/data/tutorial_regen_800
HS6=$HS_ROOT/run6
mkdir -p "$D/vllm"

[ -d "$DATA6" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
  --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
  --output "$DATA6" --max-samples 800 --seq-length 16384 --no-skip-token-freq > "$D/prepare.log" 2>&1
log_elapsed "data ready"

start_extract_server $PORT "$HS_ROOT/run6-server" "$D/vllm"
wait_health $PORT 1200
rm -rf "${HS6:?}"
"$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA6" \
  --endpoint "http://localhost:$PORT/v1" --output "$HS6" --concurrency 64 > "$D/gen.log" 2>&1
stop_server
rm -rf "${HS_ROOT:?}/run6-server"
log_elapsed "hidden states ready: $(du -sh "$HS6" | cut -f1)"

cd "$SPEC_DIR"
METRICS_JSONL="$D/train_metrics.jsonl" "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" \
  --data-path "$DATA6" --hidden-states-path "$HS6" --on-missing raise --save-path "$D/ckpt" --log-dir "$D/logs" \
  --epochs 2 --log-freq 1 > "$D/train.log" 2>&1
log_elapsed "trainer done"
rm -rf "${HS6:?}" "$D/ckpt"
log_elapsed DONE
