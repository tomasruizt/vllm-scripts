#!/usr/bin/env bash
# One GPU job that verifies the top-k/top-p kernel of a vLLM tree: kernel tests, the sampler
# and watermarking suites, compute-sanitizer memcheck and racecheck, and the randomized exact
# check (fuzz_check.py). Each step logs to STEP.log and prints its summary line.
# Usage, from a dir with fuzz_check.py: TREE=... PY=... STEPS="kernel fuzz" bash verify_job.sh
# Env: TREE (vLLM tree on PYTHONPATH, with tests/), PY, STEPS, QWEN_LOGITS, FUZZ_CASES, FUZZ_SEED, SANITIZER.
set -u
here=$PWD
py=${PY:-python3}
export PYTHONPATH=$TREE${PYTHONPATH:+:$PYTHONPATH}
kernel_tests=(tests/v1/sample/test_topk_topp_sampler.py -q -p no:cacheprovider -k TritonTopkTopp)
$py -c "import torch, triton; print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)"
for step in ${STEPS:-kernel fuzz}; do
    echo "STEP $step $(date -u +%T)"
    case $step in
    kernel) (cd "$TREE" && $py -m pytest "${kernel_tests[@]}") > $here/kernel.log 2>&1 ;;
    sample) (cd "$TREE" && $py -m pytest tests/v1/sample -q -p no:cacheprovider) > $here/sample.log 2>&1 ;;
    watermark) (cd "$TREE" && $py -m pytest tests/watermarking tests/v1/worker/test_gpu_sampler_flags.py \
        tests/model_executor/test_watermark_sample_warmup.py -q -p no:cacheprovider) > $here/watermark.log 2>&1 ;;
    memcheck) (cd "$TREE" && PYTORCH_NO_CUDA_MEMORY_CACHING=1 ${SANITIZER:-compute-sanitizer} --tool memcheck \
        --print-limit 20 $py -m pytest "${kernel_tests[@]}") > $here/memcheck.log 2>&1 ;;
    racecheck) (cd "$TREE" && ${SANITIZER:-compute-sanitizer} --tool racecheck --print-limit 20 \
        $py -m pytest "${kernel_tests[@]/TritonTopkTopp/TritonTopkTopp and exact}") > $here/racecheck.log 2>&1 ;;
    fuzz) $py fuzz_check.py "$TREE/vllm/v1/sample/ops/topk_topp_triton.py" fuzz.jsonl \
        --logits-file "$QWEN_LOGITS" --cases ${FUZZ_CASES:-400} --seed ${FUZZ_SEED:-0} > $here/fuzz.log 2>&1 ;;
    esac
    echo "$step exit=$? elapsed_time=${SECONDS}s"; grep -E "passed|failed|error|ERROR SUMMARY|cases=" $here/$step.log | tail -n 2
done
echo VERIFY_DONE
