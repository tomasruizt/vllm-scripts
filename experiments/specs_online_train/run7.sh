#!/bin/bash
# Run 7: producer BF16 vs FP8 target (extraction on), interleaved A/B/A/B on the same GPU.
# Usage: run7.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
FP8=RedHatAI/Qwen3-8B-FP8-dynamic
HF_HUB_ENABLE_HF_TRANSFER=1 uvx --from "huggingface_hub[hf_transfer]" hf download "$FP8" > "$D/download.log" 2>&1
declare -A MODELS=([bf16]=Qwen/Qwen3-8B [fp8]=$FP8)
i=0
for v in bf16 fp8 bf16 fp8; do
  i=$((i + 1))
  mkdir -p "$D/$v-r$i"
  PORT=8831 MODEL="${MODELS[$v]}" CONCURRENCIES="64 256" MODES=hs bash "$SCRIPT_DIR/run1.sh" "$D/$v-r$i"
done
echo "elapsed_time=${SECONDS}s SWEEP_DONE"
