#!/bin/bash
# E2E TPOT of vLLM main vs. the top_k_max change, interleaved on one GPU.
# Both trees share one venv: PYTHONPATH selects the vLLM source tree.
set -u
start=$(date +%s)
MODEL=RedHatAI/Qwen3-8B-FP8-dynamic
PORT=8123
VENV=~/code/vllm-topk-max/.venv
declare -A TREE=([main]=~/code/vllm-topk-main [top_k_max]=~/code/vllm-topk-max)
declare -A PROMPTS=([1]=12 [16]=160 [64]=512 [256]=1024)
export CUDA_HOME=/usr/local/cuda-13.0 PATH=$VENV/bin:$PATH
mkdir -p results logs

main() {
  for rep in 0 1; do
    for variant in main top_k_max; do run_variant "$variant" "$rep"; done
  done
  echo "elapsed_time=$(( $(date +%s) - start ))s"
}

run_variant() {
  local variant=$1 rep=$2
  PYTHONPATH=${TREE[$variant]} vllm serve $MODEL --port $PORT \
    --max-model-len 4096 --no-enable-prefix-caching --disable-uvicorn-access-log \
    > "logs/serve_${variant}_${rep}.log" 2>&1 &
  local pid=$!
  timeout 900 bash -c "until curl -sf localhost:$PORT/health; do sleep 5; done" || return
  for c in 1 16 64 256; do bench "$variant" "$rep" "$c"; done
  kill "$pid"; wait "$pid"
}

bench() {
  local variant=$1 rep=$2 c=$3
  vllm bench serve --model $MODEL --port $PORT --dataset-name random \
    --random-input-len 1024 --random-output-len 512 --ignore-eos \
    --temperature 0.6 --top-k 20 --top-p 0.95 \
    --max-concurrency "$c" --num-prompts "${PROMPTS[$c]}" --num-warmups "$c" \
    --percentile-metrics ttft,tpot,itl --save-result --result-dir results \
    --result-filename "${variant}_${rep}_c${c}.json" > "logs/bench_${variant}_${rep}_c${c}.log" 2>&1
}

main
