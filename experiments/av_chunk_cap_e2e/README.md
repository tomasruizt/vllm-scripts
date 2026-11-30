# AV: does the 1GB rejection-sampler logits cap cost throughput?

The rejection sampler caps its FP32 target-logits buffer at 1 GiB (`get_max_chunk_logits(vocab) = 2**30 // (vocab * 4)`, 1,766 logits for Qwen3-4B). AV cannot use the chunked path, so it caps its draft budget at `max_total_logits - num_reqs`. Fixed K chunks freely. The verify-all traces in [../av_alloc_headroom](../av_alloc_headroom) showed the cap halves the drafts AV verifies at c512 (68% to 34%). This experiment measures the E2E cost.

Arms (vLLM branch `tomasruizt/vllm:av-alloc-headroom`, which reads `AV_TRACE_MAX_CHUNK_BYTES` at import, tracing off):

- `cap1g`: AV on, production cap.
- `cap8g`: AV on, `AV_TRACE_MAX_CHUNK_BYTES=8GiB`.
- `avoff`: fixed K, production cap.

Protocol: one server per (arm, repeat), c in {128, 256, 512}, 3 repeats. A Latin square over 3 GPUs: every GPU runs every arm once, every repeat runs all arms at the same time on different GPUs. Mixed `speculator_benchmarks` prompts, thinking on, temp 0, max 1,024 output tokens, prefix caching off, one warmup wave per cell. Requests per cell are c times {14, 9, 6} waves at c {128, 256, 512}, for a steady window of ~30s. Metrics are steady-window throughput and TPOT ([benchmarking/aiperf.py](../../benchmarking/aiperf.py)).

Run: `make launch watch fetch-results summarize RUN_ID=<new id>`. The parquet lands in `results/<RUN_ID>/metrics.parquet`.

## Findings (2026-11-23, run `av-chunk-cap-20261123-2`)

The 1 GiB cap does not cost throughput. At c512 it cuts AV's acceptance length from 4.10 to 3.18, but throughput stays within noise of the lifted cap (+0.9% median). At c256 the capped arm is even 0.9 to 1.9% faster in every repeat, so AV's cost model over-verifies there and the cap happens to correct it. AV beats fixed K by 5 to 17% in all cells.

Qwen3-4B + DFlash2 K=8, 1x B200, medians of 3 repeats (steady-window throughput in tok/s, AL from server counters):

| c | arm | throughput | TPOT ms | AL | running p50 | cap1g vs cap8g, per repeat |
|---|---|---|---|---|---|---|
| 128 | cap1g | 33,548 | 3.81 | 4.06 | 126 | -0.1, -0.5, -0.5% |
| 128 | cap8g | 33,592 | 3.80 | 4.06 | 127 | |
| 128 | avoff | 31,758 | 4.03 | 4.23 | 127 | |
| 256 | cap1g | 38,478 | 6.57 | 4.13 | 253 | +1.7, +1.9, +0.9% |
| 256 | cap8g | 37,849 | 6.67 | 4.15 | 253 | |
| 256 | avoff | 33,700 | 7.50 | 4.23 | 253 | |
| 512 | cap1g | 41,216 | 11.98 | 3.18 | 507 | +1.1, -0.3, -0.3% |
| 512 | cap8g | 40,849 | 12.09 | 4.10 | 507 | |
| 512 | avoff | 35,411 | 13.93 | 4.24 | 506 | |

- All 27 cells pass the gates: all completed, no errors or preemptions, no queueing, running p50 >= 0.9c, steady window 36 to 52s, host load peak <= 23 busy cores.
- KV cache: 763,856 to 780,347 tokens across the 9 servers (±1%, no arm pattern). The 8 GiB cap does not shrink it.
- Repeat 2 was 8 to 15% slower in every arm on every GPU at the same time, so it is a time-slot effect. Comparisons are paired within a repeat (the arms ran simultaneously on different GPUs).
- Attempt `-1` is invalid from repeat 2 on (the old servers were not stopped, so repeat 2 hit them). Its repeat 1 agrees: cap1g vs cap8g -0.1 / +1.8 / +1.1% at c128 / 256 / 512.

```
AV_TRACE_MAX_CHUNK_BYTES={1073741824 | 8589934592} vllm serve Qwen/Qwen3-4B --max-model-len 16384 --max-num-seqs 512 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --speculative-config '{"model":"RedHatAI/Qwen3-4B-speculator.dflash2","num_speculative_tokens":8,"method":"dflash","enable_adaptive_verification":true}' --default-chat-template-kwargs '{"enable_thinking": true}' --compilation-config '{"max_cudagraph_capture_size": 4608}'
# avoff: same with "enable_adaptive_verification":false and the 1 GiB cap
aiperf profile --model Qwen/Qwen3-4B --tokenizer Qwen/Qwen3-4B --endpoint-type chat --streaming --input-file prompts/mixed.jsonl --custom-dataset-type single_turn --dataset-sampling-strategy sequential --concurrency C --request-count {14C | 9C | 6C} --warmup-request-count C --extra-inputs max_tokens:1024 --extra-inputs temperature:0
```
