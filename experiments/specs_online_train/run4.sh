#!/bin/bash
# Run 4: producer token-budget sweep on 1 GPU. Run 1 (extraction only) per --max-num-batched-tokens value, same GPU.
# Usage: run4.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
D=$1
for b in ${BUDGETS:-8192 16384 32768 65536}; do
  mkdir -p "$D/mnbt$b"
  VLLM_EXTRA="--max-num-batched-tokens $b" CONCURRENCIES="64 256" MODES=hs bash "$SCRIPT_DIR/run1.sh" "$D/mnbt$b"
done
echo "elapsed_time=${SECONDS}s DONE"
