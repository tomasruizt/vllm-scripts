#!/bin/bash
# One-time host setup: speculators checkout, vLLM and Speculators venvs, model weights, prepared UltraChat data.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$ROOT/data" "$HF_HUB_CACHE"

[ -d "$SPEC_DIR" ] || git clone -q https://github.com/vllm-project/speculators.git "$SPEC_DIR"
git -C "$SPEC_DIR" fetch -q origin && git -C "$SPEC_DIR" checkout -q "$SPEC_REV"
log_elapsed "clone done"

HF_HUB_ENABLE_HF_TRANSFER=1 uvx --from "huggingface_hub[hf_transfer]" hf download "$MODEL" > "$ROOT/download.log" 2>&1 &
DL_PID=$!

[ -x "$VLLM_PY" ] || uv venv -q -p 3.12 "$ROOT/vllm-venv"
uv pip install -q -p "$VLLM_PY" "vllm[bench]" -e "$SPEC_DIR/hs_connectors"
log_elapsed "vllm venv done: $("$VLLM_PY" -c 'import vllm; print(vllm.__version__)')"

[ -x "$SPEC_PY" ] || uv venv -q -p 3.12 "$ROOT/spec-venv"
uv pip install -q -p "$SPEC_PY" -e "$SPEC_DIR/hs_connectors" -e "$SPEC_DIR" scipy
log_elapsed "speculators venv done"

wait "$DL_PID"
log_elapsed "model download done"

[ -d "$DATA" ] || "$ROOT/spec-venv/bin/speculators" prepare-data --model "$MODEL" \
  --data hf:inference-optimization/speculators-ci-datasets:tutorial_regen \
  --output "$DATA" --max-samples 5000 --seq-length 16384 --no-skip-token-freq
"$SPEC_PY" "$(dirname "$0")/make_prompts.py" "$DATA" "$MODEL" "$PROMPTS"
log_elapsed "data done"
echo SETUP_DONE
