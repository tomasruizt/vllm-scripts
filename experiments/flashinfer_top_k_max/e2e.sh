#!/bin/bash
# E2E TPOT of vLLM main vs. the top_k_max change, interleaved on one GPU.
# Usage: bash e2e.sh <main-sha> <pr-sha>
set -u
source "$(dirname "$0")/common.sh" "$@"
declare -A PROMPTS=([1]=12 [16]=160 [64]=512 [256]=1024)

main() {
  start_monitors logs
  for rep in 0 1; do
    for variant in main top_k_max; do run_variant "$variant" "$rep"; done
  done
  stop_monitors
  echo "elapsed_time=${SECONDS}s"
}

run_variant() {
  local variant=$1 rep=$2
  serve_variant "$variant" "logs/serve_${variant}_${rep}" || return
  for c in 1 16 64 256; do bench "$variant" "$rep" "$c"; done
  stop_server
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
