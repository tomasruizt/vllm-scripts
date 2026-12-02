#!/usr/bin/env bash
# Venvs (vLLM, SGLang, AIPerf, each pinned) and model weights into VENVS and HF_HOME. Idempotent.
set -euo pipefail
VENVS=${VENVS:?set VENVS}
: "${HF_HOME:?set HF_HOME}"
export UV_PYTHON_INSTALL_DIR=$VENVS/uv-python UV_CACHE_DIR=$VENVS/uv-cache

venv() {
    local name=$1
    shift
    [[ -x $VENVS/$name/bin/python ]] && return
    uv venv -q --python 3.12 --managed-python "$VENVS/$name"
    uv pip install -q --python "$VENVS/$name/bin/python" "$@"
}

venv vllm vllm==0.34.0 &
venv sglang 'sglang[all]==0.5.23' &
venv aiperf aiperf==0.13.0 &
wait
"$VENVS/vllm/bin/vllm" download-kernels > /dev/null  # otherwise FlashInfer JIT-compiles at every server start
for repo in RedHatAI/gemma-4-31B-it-FP8-block google/gemma-4-31B-it-assistant RedHatAI/gemma-4-31B-it-speculator.dflash; do
    "$VENVS/vllm/bin/hf" download "$repo" > /dev/null
done
"$VENVS/vllm/bin/python" -c 'import vllm; print("vllm", vllm.__version__)'
"$VENVS/sglang/bin/python" -c 'import sglang; print("sglang", sglang.__version__)'
echo "SETUP_DONE elapsed_time=${SECONDS}s"
