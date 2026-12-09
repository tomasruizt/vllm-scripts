#!/usr/bin/env bash
# One-time setup on an SSH + chg host: GLM-5.3-Flash weights into the shared HF cache, a vLLM venv at COMMIT
# (precompiled kernels) and an AIPerf venv. Usage: host_setup.sh WORKDIR COMMIT
set -euo pipefail
work=$1 commit=$2
revision=46a050bec13002ad29ee795c16e61cf4fa3c4a9c
export CUDA_HOME=/usr/local/cuda-13.0
uvx --from huggingface_hub hf download zai-org/GLM-5.3-Flash --revision $revision > "$work/download.log" 2>&1 &
download=$!

git -C ~/code/vllm fetch -q origin "$commit"
[[ -d $work/vllm ]] || git -C ~/code/vllm worktree add -q --detach "$work/vllm" "$commit"
cd "$work/vllm"
[[ -x .venv/bin/python ]] || uv venv -q --python 3.12 .venv
VLLM_USE_PRECOMPILED=1 uv pip install -q --python .venv/bin/python -e .
uv pip install -q --python .venv/bin/python ninja
[[ -x $work/aiperf-venv/bin/aiperf ]] || { uv venv -q --python 3.12 "$work/aiperf-venv" && uv pip install -q --python "$work/aiperf-venv/bin/python" aiperf==0.13.0; }
echo "INSTALL_DONE elapsed_time=${SECONDS}s"
wait $download
echo "SETUP_DONE elapsed_time=${SECONDS}s"
