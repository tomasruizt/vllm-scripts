#!/bin/bash
# Run 18: loader throughput to the GPU with short batches (8192 tokens, as the Muse Spark DFlash2 recipe), stock
# pinning vs slots (1 GPU). Same setup as run 15 otherwise (16 workers, prefetch 4, H2D), 2 interleaved passes.
# Usage: run18.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
HS=$HS_ROOT/run11
[ -d "$HS" ] || bash "$SCRIPT_DIR/run11.sh" "$D/gen"
export TOTAL_SEQ_LEN=8192
for pass in 1 2; do
  for mode in pin slots4 slots8 slots16 slots32; do
    name=$mode-p$pass
    "$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$LOADER_DATA" "$HS" "$D/$name.json" 16 4 "$mode" 1 45 \
      > "$D/$name.log" 2>&1 || true
    log_elapsed "$name done"
  done
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
