#!/bin/bash
# Run 23: diagnose run 22's "resource already mapped" with the PR loader alone (CUDA_LAUNCH_BLOCKING, per-tensor copies).
# Usage: run23.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8903
BRANCH=$ROOT/slots-branch
DATA20=$ROOT/data/tutorial_regen_2000
HS20=$HS_ROOT/run20
if [ ! -d "$HS20" ]; then
  mkdir -p "$D/vllm"
  start_extract_server $PORT "$HS_ROOT/run23-server" "$D/vllm"
  wait_health $PORT 1200
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS20" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run23-server"
  log_elapsed "hidden states ready"
fi
(cd "$SCRIPT_DIR" && DEBUG_COPY=1 CUDA_LAUNCH_BLOCKING=1 PYTHONPATH=$BRANCH/src:$BRANCH/hs_connectors/src "$SPEC_PY" \
  bench_branch.py "$DATA20" "$HS20" "$D/loader-pr.json" 4 30 > "$D/loader-pr.log" 2>&1) || log_elapsed "loader-pr FAILED"
log_elapsed SWEEP_DONE
