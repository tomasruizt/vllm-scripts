# Profiling GLM-5.3-Flash on vLLM

Two tools for looking inside the serving runs of [../glm53_agentx](../glm53_agentx), on the same setup (B200, FP8 weights, FP8 KV cache):

- A step-time microbenchmark with `vllm bench forward` (`forward.sh`).
- A trial of the NVIDIA Nsight Perf SDK for AI on a server under AgentX load (`nsight.sh`).

## Step-time microbenchmark

`forward.sh` times single steps with `vllm bench forward` (TP4, real weights, MTP 5, step including drafter and sampler, 30k tokens of context per request):

| Step | Median (ms) |
|---|---|
| 1 request | 7.9 |
| 4 requests | 11.0 |
| 8 requests | 13.4 |
| 10 requests | 14.8 |
| 11 requests | 15.2 |
| 16 requests | 16.8 |
| 24 requests | 18.5 |
| 32 requests | 21.2 |
| 8 requests + 2k-token prefill chunk | 54.7 |
| 8 requests + 8k-token prefill chunk | 163.6 |
| 8k-token prefill chunk alone | 157.6 |

- A prefill chunk in a step delays every request decoding in that step: 164 ms with an 8k-token chunk against 13 ms without. That is a prefill speed of about 52k tok/s.
- `vllm bench forward` does not engage GLM-5.3-Flash's specialized decode (`decode_backend=latency_specialized`), so these are stock-path times. In serving, the specialized path is active by default on this setup. It covers decode-only steps of up to 64 rows (10 requests with MTP 5) and falls back to the stock path beyond that or when a step contains prompt rows. At c1 a serving step takes about 6.7 ms (1.87 ms ITL x 3.6 accepted tokens) against 7.9 ms here, so the specialized path is worth about 15% per step.
- With the default memory settings the benchmark ran out of GPU memory from 11 requests on, hence the short context and `--gpu-memory-utilization 0.6`.

## NVIDIA Nsight Perf SDK for AI

The [Nsight Perf SDK for AI](https://github.com/NVIDIA/nsight-perf-sdk-for-ai) (beta preview update 1, 2026-11-17) is an always-on GPU and CUDA tracer. A daemon runs next to the workload, so a serving process can be traced without restarting it under a profiler, and the trace exports to Perfetto or to DuckDB and parquet. `nsight.sh` traces a vLLM server under an AgentX workload on one B200.

Status: the setup works. `nsight-c8-5` is a complete traced serving run with GPU kernel timings, on the small clone (see "Runs"). The real model at TP4 is not traced yet.

### What it takes on a B200 node

Node: kernel driver 595.71.05. Image: `vllm/vllm-openai:nightly` with CUDA 13.0. The SDK asks for driver 620 and CUDA 13.5.

- **Prebuilt release:** the x86_64 tarball works as is, with daemon, server and exporter in one container (user-local daemon, no installation).
- **CUDA 13.5 user-mode driver:** nothing is traced until the server loads it. The compat package (`cuda-compat-13-5`) on `LD_LIBRARY_PATH` of the server is enough, the kernel driver can stay at 595.
- **`CAP_PERFMON` for the daemon:** needed for GPU kernel timings and PM counters. Without it, the SDK's own smoke test reports 0 GPU kernel events, and the trace only has the CPU side (API calls, launches with kernel names) and memcpy timings. With it, the smoke test passes on this driver. The alternative is to open profiling to all users on the node (`NVreg_RestrictProfilingToAdminUsers=0`).
- **OpenShift:** the capability needs a service account with a matching SCC. The one we used forbids projected volumes, so the pod sets `automountServiceAccountToken: false`, otherwise admission fails.
- **NVTX:** vLLM emits no NVTX ranges, so the trace cannot attribute GPU time to step types (prefill, decode) yet. Push-pop ranges around the step would enable that.

### Runs

Model: `inference-optimization/GLM-5.3-Flash-2.6B-A2.3B-small` (a small clone of GLM-5.3-Flash without MTP weights, so no speculative decoding), one B200, AgentX at c8 for 300 s.

| Run | Daemon capability | Outcome |
|---|---|---|
| `nsight-c8-1` | none | Complete: 54 requests, 0 errors, 14 snapshots, 191 MB of parquet. CPU-side trace only. |
| `nsight-c8-2`, `nsight-c8-4` | `CAP_PERFMON` | Trace with GPU timings, but it only covers server startup: the AgentX client failed on its setup (incomplete HF cache on a fresh disk, fixed in the scripts since). |
| `nsight-c8-5` | `CAP_PERFMON` | Complete: 54 requests, 0 errors, 15 snapshots, 338 MB of parquet. Trace with GPU timings over startup and serving. |

What `nsight-c8-1` shows about vLLM (324 s of serving, CPU side):

- 88,148 CUDA graph launches from 104 distinct graphs, so about 272 steps/s.
- About 34 immediate kernel launches per step outside the graph (sampler and bookkeeping, e.g. `TopPSamplingFromProbKernel`, `cunn_SoftMaxForward`, `_token_request_mapping_kernel`), plus about 9 async memcpys.
- The driver calls take about 190 µs of CPU time per step (5% of the step), tracing overhead included. There is no untraced baseline for this run.

What the `CAP_PERFMON` traces add: GPU start and end times for every kernel and PM counter samples. In `nsight-c8-5` that is 5,135,707 CUDA graph node launches and 2,141,418 immediate launches (all with GPU start and end times) and 418,997 PM counter samples.

Kernel time on the GPU in `nsight-c8-5` (427 s of trace, startup included): 40.3 s in CUDA graph nodes and 28.5 s in immediate launches. The largest kernels by GPU time:

| Kernel | Launches | GPU time (s) | Share |
|---|---|---|---|
| `nvjet_sm100_tst_192x8_64x8_2x1_v_bz_splitK_TNT` (GEMM) | 62,365 | 11.9 | 17.3% |
| vLLM CuTe DSL linear kernel | 561,432 | 6.9 | 10.0% |
| `bmm_Bfloat16...s6` | 138,654 | 6.7 | 9.7% |
| `nvjet_sm100_tst_128x8_64x12_2x1_v_bz_splitK_TNT` (GEMM) | 127,847 | 4.4 | 6.4% |
| `cunn_SoftMaxForward` | 63,571 | 2.8 | 4.1% |

## Running it

The model disk, the CPU pod and the AgentX client come from [../glm53_agentx](../glm53_agentx). Both folders take the same `make` variables for cluster, namespace, node and resource prefix. For `make nsight`, the namespace must have a service account (`PROFILER_SA`) that may add `CAP_PERFMON`.

```bash
make -C ../glm53_agentx box prepare NS=<namespace>     # once per namespace: disk, weights, client, traces
make prepare NS=<namespace>                            # small clone, SDK and CUDA 13.5 compat package onto the disk
make forward RUN_ID=forward-1 NS=<namespace>           # step-time microbenchmark, 4 GPUs
make nsight CONC=8 DURATION=300 RUN_ID=nsight-c8-1 NS=<namespace>
make fetch-results RUN_ID=nsight-c8-1 NS=<namespace>   # logs, forward.json or the parquet export into results/ (git-ignored)
```

Smoke-test changes to `forward.sh` on one GPU with the small clone before spending 4 GPUs: `make forward GPUS=1 MEM=128Gi MODEL=inference-optimization/GLM-5.3-Flash-2.6B-A2.3B-small REVISION= LOAD_FORMAT=dummy RUN_ID=forward-smoke-1`.

The trace tables are in `results/<run>/nvtrace/*/parquet_export/`, with `schema.sql` next to them. Example, CPU time per driver call:

```bash
duckdb -c "select driver_api_function_name, count(*) n, round(sum(end_utc_ns - start_utc_ns) / 1e9, 2) cpu_s
           from 'cuda_driver_api_calls.parquet' group by 1 order by cpu_s desc limit 10"
```
