#!/bin/bash
# Run 24: best --loader-slots on Blackwell (1 B200 trainer per run), PR #1523 branch, offline training like run 21
# (60 steps over the 2,000-sample set). N = 0 (main), 4, 8, 12, 16 run at the same time on 5 GPUs (24 CPUs each on average, about
# a B200 node's share per GPU), then again with the GPUs rotated. Usage: run24.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8904
BRANCH=$ROOT/slots-branch
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src
DATA20=$ROOT/data/tutorial_regen_2000
HS=$HS_ROOT/run24
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
SLOTS=(0 4 8 12 16)  # 0 is main's DataLoader

prepare() {
  [ -d "$DATA20" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
    --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
    --output "$DATA20" --max-samples 2000 --seq-length 16384 --no-skip-token-freq > "$D/prepare.log" 2>&1
  mkdir -p "$D/vllm"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} start_extract_server $PORT "$HS_ROOT/run24-server" "$D/vllm"
  wait_health $PORT 1200
  "$ROOT/spec-venv/bin/speculators" generate-offline-data --model "$MODEL" --preprocessed-data "$DATA20" \
    --endpoint "http://localhost:$PORT/v1" --output "$HS" --concurrency 64 > "$D/gen.log" 2>&1
  stop_server
  rm -rf "${HS_ROOT:?}/run24-server"
  log_elapsed "hidden states ready: $(du -sh "$HS" | cut -f1)"
}

train() {  # train <name> <loader_slots> <gpu>
  mkdir -p "$D/$1"
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$BRANCH_PATH METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --data-path "$DATA20" --hidden-states-path "$HS" \
    --on-missing raise --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 \
    --max-steps 60 --log-freq 1 --loader-slots "$2" > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
}

prepare
for rep in 1 2; do
  for i in 0 1 2 3 4; do
    train "slots${SLOTS[$i]}-r$rep" "${SLOTS[$i]}" "${GPUS[$(( (i + rep - 1) % 5 ))]}" &
  done
  wait
  log_elapsed "rep $rep done"
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
