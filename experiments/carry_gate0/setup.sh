#!/bin/bash
# Envs for the carry experiment on one CUDA node: the vLLM fork (precompiled wheels of
# its upstream base, the branch changes only Python), the speculators fork, Qwen3-4B,
# and the random-init drafter config. Run from the experiment dir (~/code/carry-exp).
set -euo pipefail
START=$(date +%s)
log() { echo "elapsed_time=$(( $(date +%s) - START )) $*"; }
VLLM_COMMIT=be5189c2bbf72146af8dff23f296a0884d1b2cb9  # tomasruizt/vllm carry-gate0
VLLM_BASE=a43016526df7be761f82ed02cb6a0cfaf0d52264    # vLLM main on 2026-12-06
SPEC_COMMIT=8275d70ada8f09683760dd41a68a882339eb05e1  # tomasruizt/speculators carry-dflash (reported runs: 1cfb8bc9, before the duplicate-slot fix)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
EXP=$PWD

checkout() {  # repo commit dir
    mkdir -p "$3" && cd "$3"
    [ -e .git ] || { git init -q && git remote add origin "$1"; }
    git fetch -q --depth 1 origin "$2" && git checkout -q -f "$2"
}

checkout https://github.com/tomasruizt/vllm.git $VLLM_COMMIT ~/code/vllm-carry
uv venv -q --python 3.12 .venv
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=$VLLM_BASE \
    uv pip install -q --python .venv/bin/python -e . datasets --torch-backend=auto
cp "$EXP/run.py" carry_run.py
log "vllm env ready"

checkout https://github.com/tomasruizt/speculators.git $SPEC_COMMIT ~/code/speculators-carry
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e . aiohttp
log "speculators env ready"

HF_HUB_ENABLE_HF_TRANSFER=1 uvx -q --from "huggingface_hub[hf_transfer]" hf download Qwen/Qwen3-4B > /dev/null
# The z-lab b16 architecture in speculators format, then its config alone: random init.
cd "$EXP"
~/code/speculators-carry/.venv/bin/python -c 'from speculators.convert.entrypoints import convert_model; convert_model(model="z-lab/Qwen3-4B-DFlash-b16", verifier="Qwen/Qwen3-4B", algorithm="dflash", output_path="zlab-b16-spec")'
mkdir -p scratch-init && cp zlab-b16-spec/config.json zlab-b16-spec/config.py scratch-init/
log "SETUP_DONE"
