#!/bin/bash
# KV cache size of main vs. the PR head, and a GPU sync check on the PR's sampling path.
# Usage: bash check.sh <main-sha> <pr-sha>
set -u
source "$(dirname "$0")/common.sh" "$@"

main() {
  for variant in main top_k_max; do run_variant "$variant"; done
  grep -H "GPU KV cache size" logs/check_serve_*/server.log
  echo "elapsed_time=${SECONDS}s"
}

# The PR server runs with VLLM_GPU_SYNC_CHECK=error and serves requests with mixed
# top-k (including one without top-k) to exercise both FlashInfer paths.
run_variant() {
  local variant=$1
  if [[ $variant == top_k_max ]]; then export VLLM_GPU_SYNC_CHECK=error; else unset VLLM_GPU_SYNC_CHECK; fi
  serve_variant "$variant" "logs/check_serve_${variant}" || return
  [[ $variant == top_k_max ]] && send_requests
  stop_server
}

send_requests() {
  local pids=()
  for k in 20 50 -1 20 5; do
    curl -s localhost:$PORT/v1/completions -H 'Content-Type: application/json' -d \
      "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":32,\"temperature\":0.6,\"top_p\":0.95,\"top_k\":$k}" \
      -o /dev/null -w "top_k=$k http=%{http_code}\n" &
    pids+=($!)
  done
  wait "${pids[@]}"
}

main
