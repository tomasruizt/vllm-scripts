#!/bin/bash
# Run 8: is the DP2 per-GPU loss caused by extraction? DP2 with extraction vs plain DP2, interleaved on the same 2 GPUs.
# Usage: run8.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
D=$1
i=0
for mode in hs plain hs plain; do
  i=$((i + 1))
  mkdir -p "$D/$mode-r$i"
  PORT=8851 VLLM_EXTRA="--data-parallel-size 2" CONCURRENCIES="64 256" MODES=$mode bash "$SCRIPT_DIR/run1.sh" "$D/$mode-r$i"
done
echo "elapsed_time=${SECONDS}s SWEEP_DONE"
