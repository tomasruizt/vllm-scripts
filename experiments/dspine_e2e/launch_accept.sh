#!/usr/bin/env bash
# Per-position acceptance runs, one after another on one GPU. A variant is
# k<num_spec_tokens>-<think|nothink>[-prob][-av], e.g. VARIANTS="k15-think k15-think-prob" (-prob: probabilistic drafting).
set -euo pipefail
export ROOT=${ROOT:?}
cd "$ROOT"
trap 'printf "%s\n" "$?" > launch-exit-code.txt' EXIT
export CUDA_HOME=/usr/local/cuda-13.0
export TREE=${TREE:-$HOME/code/vllm-dspine-perf}
export PATH="$TREE/.venv/bin:$CUDA_HOME/bin:$PATH"
export HF_HOME=${HF_HOME_DIR:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1
unset VLLM_USE_V2_MODEL_RUNNER
export VARIANTS=${VARIANTS:-k15-nothink k15-think k7-nothink}
export PROMPTS=${PROMPTS:-qualitative.jsonl} EXTRA_ARGS=${EXTRA_ARGS:-}  # EXTRA_ARGS: passed to every variant
git -C "$TREE" log -1 --format='%H %s' > tree-commit.txt
git -C "$TREE" diff > tree-diff.patch

run_variant() {
    local v=$1 k=${1%%-*} think=() method=greedy av=()
    [[ $v == *-think* ]] && think=(--thinking)
    [[ $v == *-prob* ]] && method=probabilistic
    [[ $v == *-av ]] && av=(--av)
    python accept_per_pos.py --prompts "$PROMPTS" --out "accept-$v-{sampling}.jsonl" \
        --num-spec-tokens "${k#k}" "${think[@]}" --draft-sample-method $method "${av[@]}" $EXTRA_ARGS > "$v.log" 2>&1
}
run_all() { set -e; nvidia-smi --query-gpu=index,name --format=csv,noheader; for v in $VARIANTS; do run_variant "$v"; done; }
export -f run_variant run_all
chg run --gpus 1 --wait 3h --timeout 2h --note "DSpine per-position acceptance" -- bash -c run_all
