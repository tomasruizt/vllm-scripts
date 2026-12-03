# Gemma 4 31B FP8 on one GPU: vLLM vs SGLang, speculative decoding, H100 vs B200

Which engine and speculative decoding setup serves `RedHatAI/gemma-4-31B-it-FP8-block` fastest on one GPU, and is a B200 cheaper per output token than an H100.

## Results

vLLM 0.34.0 with MTP K=5 is the fastest setup on both GPUs. The B200 is cheaper per output token than the H100 at every interactivity target, at neo-cloud and at AWS prices. Each engine runs with its best attention setup (see Engine gotchas): vLLM on B200 with `--block-size 32`, SGLang with Triton on H100 and `trtllm_mha` (its default) on B200.

![Throughput vs interactivity](img/throughput-interactivity.png)

Peak output throughput per GPU (tok/s):

| Variant | H100 | B200 |
|---|---|---|
| vLLM, MTP K=5 | **1806** (c32) | **4424** (c128) |
| vLLM, DFlash K=7 | 1664 | 3700 |
| vLLM, no SD | 1190 | 3329 |
| SGLang, MTP K=5 | 656 | 3704 |
| SGLang, no SD | 864 | 3022 |

- At c1, vLLM MTP reaches 179 tok/s/user on H100 and 293 tok/s/user on B200. SGLang MTP reaches 108 on H100 and ties vLLM on B200 (294).
- MTP acceptance length is about 2.9 to 3.1 for both engines.
- SGLang on H100 is capped by KV memory: it reserves sliding-window KV for every running request, so only 24 requests fit.
- Repeats agree within about 4%. vLLM on H100 has 3 repeats per point, the others 2. On H100 the two engines ran on separate GPU sets at the same time.

Cost of the best variant (vLLM MTP K=5) at a minimum interactivity, in $ per 1M output tokens:

| Interactivity | H100 neo-cloud ($3.99/h) | B200 neo-cloud ($6.99/h) | H100 AWS ($6.88/h) | B200 AWS ($14.24/h) |
|---|---|---|---|---|
| ≥ 50 tok/s/user | 0.61 | **0.47** | 1.06 | **0.96** |
| ≥ 100 tok/s/user | 1.17 | **0.56** | 2.01 | **1.15** |
| ≥ 150 tok/s/user | 1.97 | **0.74** | 3.40 | **1.52** |
| ≥ 250 tok/s/user | not reached | 1.97 | not reached | 4.02 |

![Cost, neo-cloud prices](img/cost-neo-cloud.png)
![Cost, AWS prices](img/cost-aws.png)

The winning server command (drop `--block-size 32` on H100):

```bash
vllm serve RedHatAI/gemma-4-31B-it-FP8-block --language-model-only --block-size 32 \
  --speculative-config '{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":5}' \
  --max-num-seqs 128 --max-model-len 8192 --max-cudagraph-capture-size 768 --no-enable-prefix-caching
```

SGLang, best setup per GPU (H100: `--max-running-requests 24 --mem-fraction-static 0.9`, B200: `96` and `0.94`, with `SGLANG_SWA_EVICTION_INTERVAL=32`):

```bash
python -m sglang.launch_server --model-path RedHatAI/gemma-4-31B-it-FP8-block --max-running-requests 96 \
  --cuda-graph-max-bs-decode 96 --mem-fraction-static 0.94 --max-prefill-tokens 8192 --context-length 8192 \
  --disable-radix-cache --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-31B-it-assistant \
  --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1
```

## Setup

- Engines: vLLM 0.34.0 and SGLang 0.5.23 (pinned in [setup.sh](setup.sh)), AIPerf 0.13.0.
- Variants ([run.sh](run.sh)): no speculative decoding, MTP with `google/gemma-4-31B-it-assistant` at K=5 (vLLM `method: mtp`, SGLang cookbook flags `NEXTN, steps 5, draft tokens 6, topk 1`), and vLLM DFlash with `RedHatAI/gemma-4-31B-it-speculator.dflash` at K=7.
- Workload ([benchmark.yaml](benchmark.yaml)): SPEED-Bench throughput-1K prompts, closed loop at fixed concurrency, `max_completion_tokens: 1024`, Gemma's default sampling (temperature 1.0, top_p 0.95, top_k 64), prefix caching off, 8k context. Each server gets a 40 s warmup cell at c8 before measuring, since SGLang JIT-compiles kernels on its first requests.
- Prompt order ([interleave_dataset.py](interleave_dataset.py)): the three SPEED-Bench categories (high, low, mixed entropy) alternate and AIPerf reads them sequentially, so short c1 cells see a balanced mix. With a global shuffle, c1 got 58% high-entropy prompts, a lower AL and a slower TPOT than c4.
- Layout ([launch.sh](launch.sh)): Latin square, lane i serves every variant on GPU i starting at variant i, so GPU differences hit every variant equally.
- Metrics ([summarize.py](summarize.py)): steady-window output throughput and TPOT from `benchmarking.aiperf`, AL from server counters. [plot.py](plot.py) draws the throughput-interactivity curves and $ per 1M output tokens. Cells with errors, a cold start (JIT) or a throttled GPU (busy SM clock below 85% of the median) are excluded.

## Engine gotchas

- vLLM 0.34.0 on B200: by default the head-512 global layers get 128-token pages, and FlashInfer TRT-LLM has no context kernel for that, so the server crashes. `--block-size 32` gives them 64-token pages, which keeps TRT-LLM attention for prefill and decode with full CUDA graphs. The alternative `--attention-config.use_trtllm_attention=false` runs, but forces PIECEWISE graphs with speculative decoding and makes the MTP step 1.6x slower (17.3 vs 10.5 ms at c1).
- SGLang 0.5.23 on B200 uses `trtllm_mha` and verifies drafts with the TRT-LLM decode kernel (split KV, full graphs). On H100 it uses Triton, whose verify path has no KV split and costs about 12.5 ms more per step. `trtllm_mha` on H100 refuses MTP (head dim 512), and `fa4` gives MTP an AL of 1.26 (likely a bug) and is slower than Triton without SD.
- SGLang reserves sliding-window KV for every running request up front. On H100 80 GB only 24 running requests fit with BF16 KV (`SGLANG_SWA_EVICTION_INTERVAL=32 --max-prefill-tokens 8192 --mem-fraction-static 0.9`), on B200 96 (`--mem-fraction-static 0.94`).
- RH-h100-3 GPU 2 throttles (86 C, 1330 MHz), its cells are excluded by the SM clock check in [plot.py](plot.py).

## Run

```bash
python interleave_dataset.py <speed-bench throughput_1k.jsonl> results/throughput_1k_interleaved.jsonl
make setup                                   # venvs and weights on the H100 host
make deploy launch RUN_ID=<id> CONCURRENCIES="1 4 8 16 32 64" EXTRA_ENV="SGLANG_MAX_RUNNING=24 SGLANG_SWA_EVICTION_INTERVAL=32 SGLANG_MAX_PREFILL=8192 SGLANG_MEM_FRACTION=0.9"
make fetch-results summarize RUN_ID=<id> GPU=H100
make pod pod-setup                           # B200 on pirate, see pod.yaml
make pod-launch RUN_ID=<id> GPUS="0 1" EXTRA_ENV="VLLM_BLOCK_SIZE=32 SGLANG_MAX_RUNNING=96 SGLANG_SWA_EVICTION_INTERVAL=32 SGLANG_MAX_PREFILL=8192 SGLANG_MEM_FRACTION=0.94"
make pod-fetch-results summarize RUN_ID=<id> GPU=B200
python plot.py results/<h100 run> results/<b200 run> --output plots/<name>
```

## Adaptive Verification

We compared adaptive verification (AV, `"enable_adaptive_verification": true` in the speculative config, default settings) against fixed K for vLLM 0.34.0 MTP K=5 and DFlash K=7 on H100 only. All 4 variants ran interleaved on the same 4 GPUs (Latin square), so each point is the mean of 4 runs, one per GPU. AV ran with FLASH_ATTN like fixed K, and CUDA graphs covered `max_num_seqs × (K+1)` tokens. With default settings, AV is slower than fixed K at every concurrency up to c32:

| c | MTP K=5 tok/s | + AV | AV gain | DFlash K=7 tok/s | + AV | AV gain |
|---|---|---|---|---|---|---|
| 1 | 163 | 153 | -6.3% | 149 | 140 | -6.4% |
| 4 | 561 | 526 | -6.4% | 509 | 484 | -4.9% |
| 8 | 962 | 844 | -12.2% | 879 | 776 | -11.7% |
| 16 | 1431 | 1334 | -6.8% | 1373 | 1246 | -9.3% |
| 32 | 1817 | 1670 | -8.1% | 1662 | 1589 | -4.4% |
| 64 | 1754 | 1763 | +0.5% | 1600 | 1543 | -3.5% |

- Reliability: the loss is consistent, AV is slower on every one of the 4 GPUs at c1 to c32 (per-GPU paired gains range from -2.9% to -13.8%). Run-to-run spread is below 3% per point, and no cell had errors, cold starts, host contention or throttled clocks. c64 is not a clean comparison: H100 KV memory caps both variants at about 32 to 42 running requests with preemptions, so the throughput there reflects KV capacity, not verification cost.
- AV lowers the acceptance length even at c1 (MTP 2.92 to 2.80), where it should verify the full draft. At c32 it trims MTP's AL from 3.07 to 2.42, saving about 14% of step time but losing 21% of accepted tokens per step.
- Likely cause, not verified: AV prices verify tokens from dummy steps profiled at `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=8192` tokens of context per request, while this workload averages about 1.4k (1,162 input, 485 output). The overpriced tokens make AV verify too few drafts. An earlier measurement on Gemma4-31B-it with DFlash2 on H200 ([speculators#1365](https://github.com/vllm-project/speculators/pull/1365)) saw +3.8% at c128 from profiling at 400 tokens instead of 8,192.
- This contradicts the earlier Gemma4-31B-it AV notes on H200 (BF16, HumanEval, DFlash and DFlash2 at K=7, AL about 5.6), where AV tied fixed K at low concurrency and won by 4 to 10% from c32. Differences that may explain it: our lower AL (about 3), FP8 weights, the SPEED-Bench prompt mix, and Hopper attention (FLASH_ATTN instead of TRITON_ATTN).
- Not measured: AV on B200, and AV with a workload-matched profiling context. Both runs are prepared (`VARIANTS="vllm_mtp5 vllm_mtp5_av vllm_mtp5_av_ctx1536 ..."`, the `_ctx<N>` suffix sets the profiling context) but were stopped before producing results.
