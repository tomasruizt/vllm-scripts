#!/bin/bash
# Pack every regenerated <dataset>.jsonl in a data dir with prepare-data.
#   bash prepare_data.sh <data dir>
set -euo pipefail
SPEC_BIN=${SPEC_BIN:-$HOME/code/specs-online-train/spec-venv/bin}
export PYTHONPATH=$HOME/code/speculators-carry/src:$HOME/code/speculators-carry/hs_connectors/src
DATA_ARGS=()
for f in "$1"/*.jsonl; do
    [[ $f == *.errors.jsonl ]] || DATA_ARGS+=(--data "$f")
done
$SPEC_BIN/speculators prepare-data --model Qwen/Qwen3-4B "${DATA_ARGS[@]}" \
    --seq-length 4096 --output "$1/prepared" --overwrite
