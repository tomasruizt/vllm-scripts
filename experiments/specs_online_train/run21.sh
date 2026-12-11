#!/bin/bash
# Run 21: the measurements of run 20 in parallel on 4 GPUs, over the hidden states run 20 generated ($HS_ROOT/run20).
# Main and PR run at the same time on different GPUs, so both see the same host load: the loader alone on 2 GPUs
# (main, PR), then the 60-step offline training on 4 GPUs (main, PR, main, PR). Usage: run21.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
BRANCH=$ROOT/slots-branch
BRANCH_PATH=$BRANCH/src:$BRANCH/hs_connectors/src
DATA20=$ROOT/data/tutorial_regen_2000
HS20=$HS_ROOT/run20
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"

bench() {  # bench <name> <loader_slots> <gpu>
  (cd "$SCRIPT_DIR" && CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$BRANCH_PATH "$SPEC_PY" bench_branch.py "$DATA20" "$HS20" \
    "$D/$1.json" "$2" 30 > "$D/$1.log" 2>&1) || log_elapsed "$1 FAILED"
}

train() {  # train <name> <loader_slots> <gpu>
  mkdir -p "$D/$1"
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$BRANCH_PATH METRICS_JSONL="$D/$1/train_metrics.jsonl" \
    "$SPEC_PY" "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --data-path "$DATA20" --hidden-states-path "$HS20" \
    --on-missing raise --train-data-ratio 0.99 --save-path "$D/$1/ckpt" --log-dir "$D/$1/logs" --epochs 1 \
    --max-steps 60 --log-freq 1 --loader-slots "$2" > "$D/$1/train.log" 2>&1) || log_elapsed "$1 FAILED"
  rm -rf "$D/$1/ckpt"
}

bench loader-main 0 "${GPUS[0]}" &
bench loader-pr 4 "${GPUS[1]}" &
wait
log_elapsed "loader done"
train train-main-r1 0 "${GPUS[0]}" &
train train-pr-r1 4 "${GPUS[1]}" &
train train-main-r2 0 "${GPUS[2]}" &
train train-pr-r2 4 "${GPUS[3]}" &
wait
log_elapsed "train done"
rm -rf "${HS20:?}"
log_elapsed SWEEP_DONE
