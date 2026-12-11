#!/bin/bash
# Run 20: main vs speculators PR #1523 at its default (4 slots) on 1 H100, both with the branch code (main is
# --loader-slots 0). First the loader alone (bench_branch.py), then offline training (60 steps). Runs are interleaved
# main/PR/main/PR. Usage: run20.sh <out_dir>. Needs the branch at $ROOT/slots-branch.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8901
BRANCH=$ROOT/slots-branch
DATA20=$ROOT/data/tutorial_regen_2000
HS20=$HS_ROOT/run20
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src  # only for the loader and trainer, not for vLLM

prepare() {
  [ -d "$DATA20" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
    --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
    --output "$DATA20" --max-samples 2000 --seq-length 16384 --no-skip-token-freq > "$D/prepare.log" 2>&1
  mkdir -p "$D/vllm"
  start_extract_server $PORT "$HS_ROOT/run20-server" "$D/vllm"
  wait_health $PORT 1200
  rm -rf "${HS20:?}"
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS20" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run20-server"
  log_elapsed "hidden states ready: $(du -sh "$HS20" | cut -f1)"
}

bench() {  # bench <name> <loader_slots>
  (cd "$SCRIPT_DIR" && PYTHONPATH=$BRANCH_PATH "$SPEC_PY" bench_branch.py "$DATA20" "$HS20" "$D/$1.json" "$2" 30 > "$D/$1.log" 2>&1) \
    || log_elapsed "$1 FAILED"
  log_elapsed "$1 done"
}

train() {  # train <name> <loader_slots>
  mkdir -p "$D/$1"
  (cd "$BRANCH" && PYTHONPATH=$BRANCH_PATH METRICS_JSONL="$D/$1/train_metrics.jsonl" "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" \
    "${TRAIN_RECIPE[@]}" --data-path "$DATA20" --hidden-states-path "$HS20" --on-missing raise \
    --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 --max-steps 60 --log-freq 1 \
    --loader-slots "$2" > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
  log_elapsed "$1 done"
}

prepare
bench loader-main-r1 0
bench loader-pr-r2 4
bench loader-main-r3 0
bench loader-pr-r4 4
train train-main-r1 0
train train-pr-r2 4
train train-main-r3 0
train train-pr-r4 4
rm -rf "${HS20:?}"
log_elapsed SWEEP_DONE
