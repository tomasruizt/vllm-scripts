#!/bin/bash
# The vLLM sampler tests around the PR's change, at the PR commit.
# Usage: bash tests.sh <main-sha> <pr-sha>
set -eu
source "$(dirname "$0")/common.sh" "$@"
serve_env "$VENV" "${TREE[top_k_max]}"
cd "${TREE[top_k_max]}"
"$PYTHON" -m pytest -q tests/v1/worker/test_gpu_sampler_flags.py "tests/v1/sample/test_topk_topp_sampler.py::TestFlashInferDistributionMatch"
echo "elapsed_time=${SECONDS}s"
