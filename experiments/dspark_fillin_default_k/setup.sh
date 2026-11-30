#!/usr/bin/env bash
# Remote setup: vLLM upstream main tree with precompiled wheel, aiperf client, models, GSM8K.
set -euo pipefail
commit=${COMMIT:-b26e084013}
tree=${TREE:-$HOME/code/vllm-dspark-k}
export HF_HOME=${HF_HOME:-/data/tomasruizt/huggingface}
export CUDA_HOME=/usr/local/cuda-13.0
[[ -d $tree ]] || git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$tree"
cd "$tree" && git fetch -q origin main && git checkout -q "$commit"
[[ -d .venv ]] || uv venv --python 3.12 .venv
VLLM_USE_PRECOMPILED=1 uv pip install --python .venv/bin/python -e . ninja
[[ -d $HOME/code/aiperf-venv ]] || { uv venv --python 3.12 "$HOME/code/aiperf-venv" && uv pip install --python "$HOME/code/aiperf-venv/bin/python" aiperf==0.13.0; }
hf=$tree/.venv/bin/hf
for m in Qwen/Qwen3-8B mgoin/Qwen3-8B-speculator.dspark nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark RedHatAI/Mistral-Small-4-119B-2603-speculator.dspark mistralai/Mistral-Small-4-119B-2603; do
  $hf download "$m" > /dev/null
done
echo SETUP_DONE
