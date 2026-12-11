#!/bin/bash
# Run 15: loader throughput to the GPU vs number of pinned slots (1 GPU), to pick a default slot count.
# Same setup as run12 (16 workers, prefetch 4, H2D), 2 interleaved passes. Usage: run15.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
HS=$HS_ROOT/run11
[ -d "$HS" ] || bash "$SCRIPT_DIR/run11.sh" "$D/gen"
for pass in 1 2; do
  for slots in 1 2 4 8 16; do
    name=slots$slots-p$pass
    "$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$ROOT/data/tutorial_regen_800" "$HS" "$D/$name.json" 16 4 "slots$slots" 1 60 \
      > "$D/$name.log" 2>&1 || true
    log_elapsed "$name: $(tail -n 1 "$D/$name.log" | cut -c1-200)"
  done
done
rm -rf "${HS:?}"
log_elapsed SWEEP_DONE
