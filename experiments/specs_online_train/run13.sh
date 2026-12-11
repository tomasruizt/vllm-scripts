#!/bin/bash
# Run 13: offline training on 1 GPU (no vLLM during training), stock DataLoader vs pinned shared-memory slots
# (slots_loader.py), interleaved stock/slots/stock/slots. 2000 samples so an epoch (~90 steps) is longer than the
# stock prefetch buffer (64 batches). Usage: run13.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8891
DATA13=$ROOT/data/tutorial_regen_2000
HS13=$HS_ROOT/run13

prepare() {
  [ -d "$DATA13" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
    --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
    --output "$DATA13" --max-samples 2000 --seq-length 16384 --no-skip-token-freq > "$D/prepare.log" 2>&1
  mkdir -p "$D/vllm"
  start_extract_server $PORT "$HS_ROOT/run13-server" "$D/vllm"
  wait_health $PORT 1200
  rm -rf "${HS13:?}"
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA13" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS13" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run13-server"
  log_elapsed "hidden states ready: $(du -sh "$HS13" | cut -f1)"
}

train() {  # train <name> <slot_loader 0|1>
  mkdir -p "$D/$1"
  (cd "$SPEC_DIR" && SLOT_LOADER=$2 METRICS_JSONL="$D/$1/train_metrics.jsonl" "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" \
    "${TRAIN_RECIPE[@]}" --data-path "$DATA13" --hidden-states-path "$HS13" --on-missing raise \
    --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 2 --log-freq 1 \
    > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
  log_elapsed "$1 done"
}

prepare
train stock-r1 0
train slots-r2 1
train stock-r3 0
train slots-r4 1
rm -rf "${HS13:?}"
log_elapsed DONE
