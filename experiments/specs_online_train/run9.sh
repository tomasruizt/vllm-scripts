#!/bin/bash
# Run 9: DP2 scaling against single-GPU baselines on the same 2 GPUs (plain prefill, no extraction).
# Order: dp2, 1 GPU on the first, 1 GPU on the second, dp2. Usage: run9.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
D=$1
G0=${CUDA_VISIBLE_DEVICES%%,*}
G1=${CUDA_VISIBLE_DEVICES##*,}
point() {  # point <name> <gpus> <extra vllm args>
  mkdir -p "$D/$1"
  CUDA_VISIBLE_DEVICES=$2 PORT=8861 VLLM_EXTRA="$3" CONCURRENCIES="64 256" MODES=plain bash "$SCRIPT_DIR/run1.sh" "$D/$1"
}
point dp2-r1 "$G0,$G1" "--data-parallel-size 2"
point gpu$G0-r2 "$G0" ""
point gpu$G1-r3 "$G1" ""
point dp2-r4 "$G0,$G1" "--data-parallel-size 2"
echo "elapsed_time=${SECONDS}s SWEEP_DONE"
