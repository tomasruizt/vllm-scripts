#!/bin/bash
# Run 27: one 8xB200 node split between vLLM (FP8 target, DP=P) and the trainer (T ranks), online with file transfer,
# like a production run: main at 4:4 vs PR #1523 (--loader-slots $PR_SLOTS) at 5:3 and 6:2. 50 steps per run.
# Node throughput is vLLM's prompt tok/s, every token it extracts gets trained.
# Usage: PR_SLOTS=<n> run27.sh <out_dir> (8 GPUs). Needs the branch at $ROOT/slots-branch.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
PORT=8927
FP8=RedHatAI/Qwen3-8B-FP8-dynamic
BRANCH=$ROOT/slots-branch
HS_DIR=$HS_ROOT/run27
read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES//,/ }"
start_gpu_monitor "$D/gpu.csv"
echo "name,t_start,t_end" > "$D/runs.csv"

serve() {  # serve <prov_dir> <num_gpus>: the FP8 target on DP=<num_gpus> under the BF16 name, on the first GPUs
  local name=$MODEL
  local gpus; gpus=$(IFS=,; echo "${GPUS[*]:0:$2}")
  CUDA_VISIBLE_DEVICES=$gpus MODEL=$FP8 VLLM_EXTRA="--data-parallel-size $2 --served-model-name $name" \
    start_extract_server $PORT "$HS_DIR" "$1"
  wait_health $PORT 1200
  "$VLLM_PY" "$SCRIPT_DIR/scrape_vllm.py" $PORT "$1/metrics.csv" &
  SCRAPER=$!
}

train() {  # train <name> <num_ranks> <loader_slots>: the branch trainer on the last <num_ranks> GPUs
  local name=$1 ranks=$2 slots=$3
  local gpus; gpus=$(IFS=,; echo "${GPUS[*]:$((8 - ranks)):$ranks}")
  mkdir -p "$D/$name"
  local t0; t0=$(date +%s.%N)
  (cd "$BRANCH" && CUDA_VISIBLE_DEVICES=$gpus PYTHONPATH="$BRANCH/src:$BRANCH/hs_connectors/src" \
    METRICS_JSONL="$D/$name/train_metrics.jsonl" "$ROOT/spec-venv/bin/torchrun" --standalone --nproc_per_node "$ranks" \
    "$SCRIPT_DIR/train_jsonl.py" "${TRAIN_RECIPE[@]}" --vllm-endpoint "http://localhost:$PORT/v1" --on-missing generate \
    --train-data-ratio 0.99 --data-path "$DATA" --hidden-states-path "$HS_DIR" --epochs 1 --max-steps 50 \
    --save-path "$D/$name/ckpt" --log-dir "$D/$name/logs" --log-freq 1 --loader-slots "$slots" \
    > "$D/$name/train.log" 2>&1) || log_elapsed "$name FAILED"
  echo "$name,$t0,$(date +%s.%N)" >> "$D/runs.csv"
  rm -rf "$D/$name/ckpt"
}

split_run() {  # split_run <name> <vllm_gpus> <trainer_ranks> <loader_slots>
  mkdir -p "$D/$1"
  serve "$D/$1/vllm" "$2"
  train "$1" "$3" "$4"
  kill "$SCRAPER" 2>/dev/null || true
  stop_server
  rm -rf "${HS_DIR:?}"
  log_elapsed "$1 done"
}

split_run main-4v4t 4 4 0
split_run pr-4v4t 4 4 "$PR_SLOTS"
split_run main-5v3t 5 3 0
split_run pr-5v3t 5 3 "$PR_SLOTS"
split_run pr-6v2t 6 2 "$PR_SLOTS"
log_elapsed SWEEP_DONE
