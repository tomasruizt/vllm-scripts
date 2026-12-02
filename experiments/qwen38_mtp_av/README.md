# Qwen3.8-Flash-Next: no SD vs MTP vs DFlash2 (vLLM PR #66787)

Serving benchmark of `Qwen/Qwen3.8-Flash-Next-FP8` on 4x H200 (TEP4) with AIPerf and SPEED-Bench throughput-1K, comparing decoding without speculation, the native MTP head and the `incoai/Qwen3.8-Flash-Next-DFlash2` drafter. DFlash2 needs vLLM PR #66787 (aux hidden-state capture) plus the `dflash` allowlist change, and the HC-stream mean capture from mercant1982/vllm#1 for a useful acceptance length. Adaptive verification does not run on this model yet (the QSA indexer needs a ragged decode path, see the PR comments).

## Files

- `run.sh`: variants (server flags, speculative configs, source tree per variant) on top of the shared `benchmarking/serve.sh`. Usage from the run directory: `ROOT=$PWD CONCURRENCIES="1 4" REPEATS="1 2" bash run.sh nosd dflash2_k4_hcmean`, or `run.sh validate`.
- `launch.sh`: two TEP4 lanes on one 8-GPU host via `chg run` (`LANE0`, `LANE1` variant lists).
- `benchmark.yaml`: AIPerf template. Thinking on and the model's default sampling, at most 1,024 output tokens with natural EOS.
- `summarize.py`, `plot.py`: long-format `metrics.parquet` per run, and the throughput-interactivity curve (shared `reporting.aiperf_report.draw()`) plus acceptance length per concurrency.
- `clone_e2e.py`, `compare_outputs.py`: greedy E2E check on the small clone `inference-optimization/Qwen3.8-Flash-Next-0.2B-A0.2B-MTP` (dummy weights, its MTP tensors do not load).
- `Makefile`: `deploy`, `fetch-results`, `summarize`, `plot` (`RUN_IDS` combines repeats from several runs).

## Gotchas

- CUDA graphs must cover `max_num_seqs * (1 + K)` tokens. The default capture limit (512) makes every SD step above c~100 run eager. `run.sh` passes `--max-cudagraph-capture-size` from `capture_needed()`, and `check_capture()` refuses to measure if the server captured less.
- The QSA ring asserts for K >= 5 without #54912.
- Spec decode at c256 can OOM in the logits all-gather, more so with larger CUDA graphs. `SKIP_CELLS` skips known crashing cells.

## Results

Valid runs: `qwen38-pr66787-20261201` and `qwen38-pr66787-r23-20261201` (K=4, 3 repeats, default 512-token CUDA graphs, so SD at c128/c256 ran eager and is invalid). Mean acceptance length at c1 to c64: MTP 2.58 to 2.68, DFlash2 with #66787's capture 1.92 to 2.04, DFlash2 with the HC-mean capture 2.59 to 2.75. Runs marked `INVALID.txt` or `PARTIAL.txt` on the host are kept for the record only.
