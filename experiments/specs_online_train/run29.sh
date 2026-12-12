#!/bin/bash
# Run 29: does PR #1523 help across --total-seq-len and --max-anchors? Offline training, main (--loader-slots 0) vs
# PR (default 4), on the grid 8K/16K/64K tokens x 512/1536/3072 anchors, 2 repeats, about 4M tokens per run.
# 4 GPUs: main and PR run side by side. At 64K one pair at a time, since two main loaders need ~400 GB of /dev/shm.
# Usage: [CELLS="8192:512,65536:3072"] run29.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8901
BRANCH=$ROOT/slots-branch
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src
DATA20=$ROOT/data/tutorial_regen_2000
HS=$HS_ROOT/run29
TOKENS_PER_RUN=$((60 * 65536))
CELLS=${CELLS:-8192:512,8192:1536,8192:3072,16384:512,16384:1536,16384:3072,65536:512,65536:1536,65536:3072}
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
start_gpu_monitor "$D/gpu.csv"

hidden_states() {
  mkdir -p "$D/vllm"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} start_extract_server $PORT "$HS_ROOT/run29-server" "$D/vllm"
  wait_health $PORT 1200
  rm -rf "${HS:?}"
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run29-server"
  log_elapsed "hidden states ready: $(du -sh "$HS" | cut -f1)"
}

train() {  # train <name> <loader_slots> <total_seq_len> <max_anchors> <gpu>
  mkdir -p "$D/$1"
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$5 PYTHONPATH=$BRANCH_PATH METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --total-seq-len "$3" --max-anchors "$4" \
    --data-path "$DATA20" --hidden-states-path "$HS" --on-missing raise --train-data-ratio 0.99 \
    --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 --max-steps $((TOKENS_PER_RUN / $3)) --log-freq 1 \
    --loader-slots "$2" > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
}

cell() {  # cell <total_seq_len> <max_anchors> <gpu_shift>: main and PR, 2 repeats
  local name="len$1-a$2"
  local s=$3
  train "$name-main-r1" 0 "$1" "$2" "${GPUS[$(( s % 4 ))]}" &
  train "$name-pr-r1" 4 "$1" "$2" "${GPUS[$(( (s + 1) % 4 ))]}" &
  [ "$1" -lt 65536 ] || wait
  train "$name-main-r2" 0 "$1" "$2" "${GPUS[$(( (s + 2) % 4 ))]}" &
  train "$name-pr-r2" 4 "$1" "$2" "${GPUS[$(( (s + 3) % 4 ))]}" &
  wait
  log_elapsed "$name done"
}

hidden_states
i=0
for c in ${CELLS//,/ }; do
  cell "${c%:*}" "${c#*:}" $((i++))
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
