#!/usr/bin/env bash
# PR #66792 robustness work on the B200 host, one chg job, async: the kernel tests on a PR
# tree with the local worktree's changes, the review's robustness cases (robust_bench.py),
# and optionally the 112-case report suite (vr_ab.py),
# for main's kernel ("triton"), the PR head ("head", HEAD's file) and the worktree ("fix").
# Usage: robust_run.sh RUN_ID  (results: REMOTE:runs/topk-robust/RUN_ID, fetch with
#   make fetch-results REMOTE=... RUN_ID=topk-robust/RUN_ID)
# Env: REMOTE, GPU (chg --gpu-ids), LOCAL (PR worktree), HEAD_REF (git ref of "head"),
#   EXTRA (more kernels: NAME=LOCAL_PATH ...), REPORT_IMPLS (report suite impls), STEPS (default "tests robust"; add "report"), CASES (robust_bench --cases), PASSES.
set -euo pipefail
run_id=$1
remote=${REMOTE:-RH-nm-ohio-b200-01}
local_tree=${LOCAL:-$HOME/code/rh/vllm-topk-hier}
here=$(cd "$(dirname "$0")" && pwd)
out=runs/topk-robust/$run_id
tree=code/topk-robust  # a copy of a PR tree whose compiled ops link to the venv's tree
kernel=vllm/v1/sample/ops/topk_topp_triton.py
opts=(-o BatchMode=yes -o ConnectTimeout=20)

main() {
    ssh "${opts[@]}" "$remote" "mkdir -p $out/bench_fixed && { [ -d $tree ] || rsync -a --exclude .git code/topk-hier-review/ $tree/; }"
    (cd "$local_tree" && git diff --name-only --diff-filter=d fd2b7ac40f -- vllm tests benchmarks | COPYFILE_DISABLE=1 xargs tar --no-xattrs -czf -) |
        ssh "${opts[@]}" "$remote" "tar -xzf - -C $tree"
    git -C "$local_tree" show "${HEAD_REF:-HEAD}:$kernel" | ssh "${opts[@]}" "$remote" "cat > $out/head.py"
    scp -q "${opts[@]}" "$local_tree/$kernel" "$remote:$out/fix.py"
    for extra in ${EXTRA:-}; do scp -q "${opts[@]}" "${extra#*=}" "$remote:$out/${extra%%=*}.py"; done
    scp -q "${opts[@]}" "$here"/{robust_bench.py,vr_ab.py} "$remote:$out/"
    scp -q "${opts[@]}" "$here/bench_fixed/benchmark_topk_topp.py" "$remote:$out/bench_fixed/"
    (cd "$local_tree" && git rev-parse HEAD && git diff --stat) | ssh "${opts[@]}" "$remote" "cat > $out/commit.txt"
    gpu_script | ssh "${opts[@]}" "$remote" "cat > $out/gpu.sh"
    local run="chg run --gpu-ids ${GPU:-2} --timeout 90m --note topk-robust -- bash \$HOME/$out/gpu.sh"
    ssh -n "${opts[@]}" "$remote" "cd $out && setsid nohup bash -c '$run; echo EXIT \$?' > run.log 2>&1 < /dev/null & disown"
    echo "launched $remote:$out"
}

gpu_script() {
    cat <<EOF
set -u
cd \$HOME/$out
export PATH=\$HOME/code/topk-cuda-main/.venv/bin:\$PATH TRITON_CACHE_DIR=\$HOME/$out/triton
logits=\$HOME/code/qwen36-verify-logits-t1.pt
extra_args="$(for e in ${EXTRA:-}; do printf -- '--kernel %s=%s.py ' "${e%%=*}" "${e%%=*}"; done)"
extra_kernels="$(for e in ${EXTRA:-}; do printf -- '%s=%s.py ' "${e%%=*}" "${e%%=*}"; done)"
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
for step in ${STEPS:-tests robust}; do
    echo "STEP \$step \$(date -u +%T)"
    case \$step in
    tests) (cd \$HOME/$tree && PYTHONPATH=\$PWD python -m pytest tests/v1/sample/test_topk_topp_sampler.py -q -p no:cacheprovider -k TritonTopkTopp) > tests.log 2>&1; tail -n 1 tests.log ;;
    robust) python robust_bench.py results/robust.jsonl --logits-file \$logits --kernel head=head.py --kernel fix=fix.py \$extra_args --passes ${PASSES:-3} ${CASES:+--cases $CASES} > robust.log 2>&1; tail -n 1 robust.log ;;
    report) all=(${REPORT_IMPLS:-triton head fix}); n=\${#all[@]}
        for p in 0 1 2; do
        impls="\${all[*]:p%n} \${all[*]:0:p%n}"  # rotated per pass
        python vr_ab.py head=head.py fix=fix.py \$extra_kernels --implementations \$impls --check --logits-file \$logits \\
            --batch-sizes 8 16 64 128 256 512 1024 2048 --vocab-sizes 131072 248320 --output results/report_r\$p.jsonl > report_r\$p.log 2>&1
        echo "report_r\$p exit=\$?"; done ;;
    esac
done
echo GPU_DONE
EOF
}

main "$@"
