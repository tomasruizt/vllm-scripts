#!/bin/bash
# Run 11 (GPU part): pre-generate hidden states for the 800-sample set into $HS_ROOT/run11 and keep them
# for the CPU-only loader benchmark (loader_bench.sh). Usage: run11.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8881
DATA11=$LOADER_DATA
mkdir -p "$D/vllm"
[ -d "$DATA11" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
  --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
  --output "$DATA11" --max-samples $LOADER_N --seq-length 16384 --no-skip-token-freq > "$D/prepare.log" 2>&1
start_extract_server $PORT "$HS_ROOT/run11-server" "$D/vllm"
wait_health $PORT 1200
rm -rf "${HS_ROOT:?}/run11"
"$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA11" \
  --endpoint "http://localhost:$PORT/v1" --output "$HS_ROOT/run11" --concurrency 64 > "$D/gen.log" 2>&1
stop_server
rm -rf "${HS_ROOT:?}/run11-server"
log_elapsed "hidden states ready: $(du -sh "$HS_ROOT/run11" | cut -f1)"
log_elapsed DONE
