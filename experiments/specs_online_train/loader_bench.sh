#!/bin/bash
# Run 11 (CPU part, no GPU): the trainer's DataLoader alone over the hidden states from run11.sh, one config per
# line (workers prefetch pin), then a py-spy profile of the trainer's default config. Usage: loader_bench.sh <out_dir>
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/env.sh"
D=$1
HS=$HS_ROOT/run11
DATA6=$ROOT/data/tutorial_regen_800
uv pip install -q -p "$SPEC_PY" py-spy
CONFIGS=("16 4 1" "16 4 0" "4 4 1" "8 4 1" "32 4 1" "16 1 1")
for cfg in "${CONFIGS[@]}"; do
  set -- $cfg
  "$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$DATA6" "$HS" "$D/w$1_p$2_pin$3.json" "$1" "$2" "$3" > "$D/w$1_p$2_pin$3.log" 2>&1
  log_elapsed "w$1 p$2 pin$3: $(tail -n 1 "$D/w$1_p$2_pin$3.log" | cut -c1-200)"
done
"$SPEC_PY" "$SCRIPT_DIR/bench_loader.py" "$DATA6" "$HS" "$D/pyspy_run.json" 16 4 1 120 > "$D/pyspy_run.log" 2>&1 &
BENCH=$!
sleep 50
"$ROOT/spec-venv/bin/py-spy" record --pid "$BENCH" --subprocesses --duration 30 --rate 20 --format raw \
  --nonblocking -o "$D/pyspy_stacks.txt" > "$D/pyspy.log" 2>&1 || true
wait "$BENCH" || true
rm -rf "${HS:?}"
log_elapsed DONE
