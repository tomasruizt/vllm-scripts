#!/usr/bin/env bash
# One GPU job of the #66792 microbenchmarks: main's Triton kernel ("triton", the installed or
# PYTHONPATH vLLM) vs. two kernel files ("head", "new"), with the exact check: the report suite
# (synthetic + real Qwen3.6 rows, 112 cases) and the GLM-5.3 top-p rows, 3 passes with the order
# rotated, then the robustness cases of robust_bench.py.
# Usage, from a dir with head.py new.py vr_ab.py robust_bench.py bench_fixed/ and the logits:
#   PY=python bash suite_job.sh   (writes results/{report,glm}_r*.jsonl, results/robust.jsonl)
set -u
py=${PY:-python3}
qwen=${QWEN_LOGITS:-qwen36-verify-logits-t1.pt}
glm=${GLM_LOGITS:-glm53-verify-logits.pt}
batches="8 16 64 128 256 512 1024 2048"
mkdir -p results
$py -c "import torch, triton; print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)"
all=(triton head new)
for p in 0 1 2; do
    impls="${all[*]:p} ${all[*]:0:p}"  # rotated per pass
    bench=($py vr_ab.py head=head.py new=new.py --implementations $impls --check --batch-sizes $batches)
    "${bench[@]}" --logits-file "$qwen" --vocab-sizes 131072 248320 --output results/report_r$p.jsonl > report_r$p.log 2>&1
    echo "report_r$p exit=$? elapsed_time=${SECONDS}s"
    "${bench[@]}" --logits-file "$glm" --scenarios real_topp --output results/glm_r$p.jsonl > glm_r$p.log 2>&1
    echo "glm_r$p exit=$? elapsed_time=${SECONDS}s"
done
$py robust_bench.py results/robust.jsonl --logits-file "$qwen" --kernel head=head.py --kernel new=new.py > robust.log 2>&1
echo "robust exit=$? elapsed_time=${SECONDS}s"
echo SUITE_DONE
