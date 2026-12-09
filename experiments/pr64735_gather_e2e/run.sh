#!/usr/bin/env bash
# One server per arm in ARMS order on the visible GPUs, each running a discarded warmup cell and then CONCURRENCIES.
# Arms: main (the installed vLLM), pr (a copy of the installed vllm package with vLLM PR #64735 applied, first on PYTHONPATH).
# The copy keeps the compiled extensions and leaves the install untouched.
# Env: ARMS (e.g. "main pr pr main"), OUT (result dir), SCRIPTS (dir with this file, serve.sh, host_load.sh, the patch,
# benchmark.yaml), DATASET, AIPERF, PYTHON, PR_TREE (scratch dir for the patched copy).
set -uo pipefail
K=5
MAX_NUM_SEQS=32
CONCURRENCIES=${CONCURRENCIES:-1 16 32}
DURATION=${DURATION:-60}
TP=${TP:-4}
SPEC="{\"method\": \"mtp\", \"num_speculative_tokens\": $K, \"enable_adaptive_verification\": true}"
SERVER_ARGS=(--model zai-org/GLM-5.3-Flash --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c --tokenizer-mode glm5_next
  --served-model-name served --tensor-parallel-size "$TP" --kv-cache-dtype fp8 --language-model-only --reasoning-parser glm47
  --max-num-seqs $MAX_NUM_SEQS --max-model-len 16384 --no-enable-prefix-caching --disable-uvicorn-access-log)
export HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 PYTHON AIPERF
SITE=$($PYTHON -I -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
mkdir -p "$OUT" && cd "$OUT" || exit 1
cp "$SCRIPTS/serve.sh" "$SCRIPTS/host_load.sh" .
source serve.sh

main() {
  trap 'stop_server; stop_monitors; echo "DONE elapsed_time=${SECONDS}s" > status.txt' EXIT
  $PYTHON -c "import vllm; print(vllm.__version__)" > vllm-version.txt 2>&1
  make_pr_tree
  nvidia-smi --query-gpu=index,name,uuid --format=csv > gpu.txt
  start_monitors .
  local repeat=1 arm
  for arm in $ARMS; do run_session "r$repeat-$arm" "$arm" >> progress.txt 2>&1; repeat=$((repeat + 1)); done
}

run_session() {  # <dir> <arm>
  local dir=$1 arm=$2 need port c
  need=$(capture_needed $MAX_NUM_SEQS "$SPEC")
  port=$(free_port)
  set_arm "$arm"
  mkdir -p "$dir"
  $PYTHON -c 'import vllm.models.glm5next.common.sparse_indexer as m; print(m.__file__, hasattr(m, "_build_decode_gather_indices"))' > "$dir/arm-check.txt"
  serve_log START "$dir"
  start_server "$dir" "$port" "${SERVER_ARGS[@]}" --speculative-config "$SPEC" --max-cudagraph-capture-size "$need" \
    || { serve_log START_FAILED "$dir"; return; }
  serve_log HEALTHY "$dir elapsed_time=${SECONDS}s"
  check_capture "$dir" "$need" || { serve_log CAPTURE_TOO_SMALL "$dir"; stop_server; return; }
  run_cell "$dir" r0-c$MAX_NUM_SEQS "$port" "$SCRIPTS/benchmark.yaml" 20 DATASET="$DATASET"  # warmup, discarded
  for c in $CONCURRENCIES; do run_cell "$dir" r1-c$c "$port" "$SCRIPTS/benchmark.yaml" "$DURATION" DATASET="$DATASET"; done
  stop_server
}

make_pr_tree() {
  mkdir -p "$PR_TREE" && cp -r "$SITE/vllm" "$PR_TREE/"
  patch -p1 -d "$PR_TREE" --forward < "$SCRIPTS/pr64735.patch" > /dev/null || { serve_log PATCH_FAILED pr >> progress.txt; exit 1; }
}

set_arm() {  # the server and its workers import vllm from PYTHONPATH first
  export PYTHONPATH=""
  [[ $1 == main ]] || export PYTHONPATH=$PR_TREE
}

main
