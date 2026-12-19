#!/bin/bash
# KV cache size of main vs. the PR head, and a GPU sync check on the PR's sampling path.
# Usage: bash check.sh <main-sha> <pr-sha>
set -u
source "$(dirname "$0")/common.sh"
MAIN_SHA=$1
PR_SHA=$2

main() {
  setup_trees
  for variant in main top_k_max; do run_variant "$variant"; done
  grep -H "GPU KV cache size" logs/check_serve_*/server.log
  echo "elapsed_time=${SECONDS}s"
}

setup_trees() {
  git -C ${TREE[main]} fetch -q origin && git -C ${TREE[main]} checkout -q "$MAIN_SHA"
  git -C ${TREE[top_k_max]} fetch -q origin && git -C ${TREE[top_k_max]} checkout -q "$PR_SHA"
  (cd ${TREE[top_k_max]} && VLLM_USE_PRECOMPILED=1 uv pip install -q -e .)
  (cd ${TREE[top_k_max]} && git ls-files --others --ignored --exclude-standard vllm \
    | grep -v __pycache__ | cpio -pdmu ${TREE[main]} 2>/dev/null)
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
