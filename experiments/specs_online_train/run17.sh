#!/bin/bash
# Run 17: loader throughput to the GPU vs slots and intra-op threads per worker for packing (1 GPU).
# Same setup as run 15 (16 workers, prefetch 4, H2D), 2 interleaved passes. Usage: run17.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
HS=$HS_ROOT/run11
[ -d "$HS" ] || bash "$SCRIPT_DIR/run11.sh" "$D/gen"
for pass in 1 2; do
  for slots in 2 4 8; do
    for threads in 1 2 4; do
      name=slots$slots-t$threads-p$pass
      PACK_THREADS=$threads "$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$LOADER_DATA" "$HS" "$D/$name.json" \
        16 4 "slots$slots" 1 45 > "$D/$name.log" 2>&1 || true
      log_elapsed "$name done"
    done
  done
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
