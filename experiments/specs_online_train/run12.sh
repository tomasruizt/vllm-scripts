#!/bin/bash
# Run 12: trainer input pipeline to the GPU (1 GPU): stock pinning vs pinning on threads vs pinned shared-memory
# slots, 16 workers and prefetch 4 as the trainer. Generates the hidden states first if missing. Usage: run12.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
HS=$HS_ROOT/run11
[ -d "$HS" ] || bash "$SCRIPT_DIR/run11.sh" "$D/gen"
for mode in pin nopin threads4 threads8 slots8 slots16; do
  "$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$ROOT/data/tutorial_regen_800" "$HS" "$D/$mode.json" 16 4 "$mode" 1 \
    > "$D/$mode.log" 2>&1 || true
  log_elapsed "$mode: $(tail -n 1 "$D/$mode.log" | cut -c1-220)"
done
"$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$ROOT/data/tutorial_regen_800" "$HS" "$D/pyspy_run.json" 16 4 pin 1 120 \
  > "$D/pyspy_run.log" 2>&1 &
BENCH=$!
uv pip install -q -p "$SPEC_PY" py-spy
sleep 60
"$ROOT/spec-venv/bin/py-spy" record --pid "$BENCH" --subprocesses --duration 30 --rate 20 --format raw --nonblocking \
  -o "$D/pyspy_stacks.txt" > "$D/pyspy.log" 2>&1 || true
wait "$BENCH" || true
rm -rf "${HS:?}"
log_elapsed DONE
