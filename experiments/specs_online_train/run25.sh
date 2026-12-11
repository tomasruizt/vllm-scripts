#!/bin/bash
# Run 25: the loader alone (bench_branch.py, 30 s each) for main vs PR #1523 at its default, one at a time on 1 GPU
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8905
BRANCH=$ROOT/slots-branch
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src
DATA20=$ROOT/data/tutorial_regen_2000
HS20=$HS_ROOT/run20
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"

if [ ! -d "$HS20" ]; then
  mkdir -p "$D/vllm"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} start_extract_server $PORT "$HS_ROOT/run25-server" "$D/vllm"
  wait_health $PORT 1200
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS20" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run25-server"
  log_elapsed "hidden states ready"
fi

bench() {  # bench <name> <loader_slots> <gpu> [env...]
  local name=$1 slots=$2 gpu=$3; shift 3
  (cd "$SCRIPT_DIR" && env "$@" CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$BRANCH_PATH "$SPEC_PY" bench_branch.py \
    "$DATA20" "$HS20" "$D/$name.json" "$slots" 30 > "$D/$name.log" 2>&1) || log_elapsed "$name FAILED"
}

bench loader-main-r1 0 "${GPUS[0]}"
bench loader-pr-r1 4 "${GPUS[0]}"
bench loader-main-r2 0 "${GPUS[0]}"
bench loader-pr-r2 4 "${GPUS[0]}"
log_elapsed "loader done"
rm -rf "${HS20:?}"
log_elapsed SWEEP_DONE
