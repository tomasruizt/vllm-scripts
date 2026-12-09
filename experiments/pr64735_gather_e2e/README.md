# E2E A/B of vLLM PR #64735 (gather-based sparse indexer decode grouping) on GLM-5.3-Flash with AV

The PR only changes the padded (non-uniform) decode path of the GLM-5.3-Flash sparse indexer. With adaptive verification (AV) on, every decode step takes that path, so the A/B runs with AV on. Arms: `main` (vLLM `899943466`, main on 2026-12-07) and `pr` (the same install plus the PR rebased onto it, [pr64735.patch](pr64735.patch), loaded from a patched copy of the package on `PYTHONPATH`).

## Setup

4x H200 (RH-nm-frk-h200-03), one server per session, sessions in the order main, pr, pr, main, main, pr on the same GPUs.

```bash
vllm serve zai-org/GLM-5.3-Flash --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c --tokenizer-mode glm5_next \
  --tensor-parallel-size 4 --kv-cache-dtype fp8 --language-model-only --reasoning-parser glm47 \
  --max-num-seqs 32 --max-model-len 16384 --no-enable-prefix-caching --max-cudagraph-capture-size 192 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 5, "enable_adaptive_verification": true}'
```

AIPerf 0.13.0 ([benchmark.yaml](benchmark.yaml)): SPEED-Bench throughput_1k, greedy, max 1024 output tokens, 60 s per cell at c1, c16, c32, after a discarded 20 s warmup cell at c32. Metrics are steady-window TPOT ([benchmarking/aiperf.py](../../benchmarking/aiperf.py)). Step time is TPOT x acceptance length.

## Results (run pr64735-h200-20261207-1)

| c | TPOT main (ms) | TPOT pr (ms) | TPOT change | Step time change |
|---|---|---|---|---|
| 1 | 3.731 | 3.668 | -1.7% | -0.25 ms |
| 16 | 9.535 | 9.468 | -0.7% | -0.56 ms |
| 32 | 12.513 | 12.340 | -1.4% | -0.81 ms |

Medians of 3 sessions per arm. The PR is faster in all 9 adjacent main/pr session pairs. All cells pass the validity gates (no errors, preemptions or queueing, host load at most 9 busy cores).

The PR was merged. [bench_gather.py](bench_gather.py) is the per-layer microbenchmark (torch only, any GPU) behind the estimate.

Reproduce: `make host-setup`, then `make host-launch RUN_ID=...`, `make host-watch`, `make host-fetch-results summarize`.
