#!/bin/bash
# Run 5: producer scaling on 2 GPUs, DP2 vs TP2 (extraction on), interleaved A/B/A/B on the same GPU pair.
# Usage: run5.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
D=$1
declare -A EXTRA=([dp2]="--data-parallel-size 2" [tp2]="--tensor-parallel-size 2")
i=0
for v in dp2 tp2 dp2 tp2; do
  i=$((i + 1))
  mkdir -p "$D/$v-r$i"
  PORT=8821 VLLM_EXTRA="${EXTRA[$v]}" CONCURRENCIES="64 256" MODES=hs bash "$SCRIPT_DIR/run1.sh" "$D/$v-r$i"
done
echo "elapsed_time=${SECONDS}s SWEEP_DONE"
