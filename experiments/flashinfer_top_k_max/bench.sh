#!/bin/bash
# Microbenchmark of FlashInfer's top-k/top-p sampler with and without top_k_max (bench.py).
# Usage: bash bench.sh <main-sha> <pr-sha>
set -eu
source "$(dirname "$0")/common.sh" "$@"
serve_env "$VENV" "${TREE[top_k_max]}"
"$PYTHON" bench.py --vllm-root "${TREE[top_k_max]}" --out results/bench.parquet
echo "elapsed_time=${SECONDS}s"
