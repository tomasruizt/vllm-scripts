# Resolved config log: variety run

Exercises the `Resolved config after model load: {...}` line of [vllm#71087](https://github.com/vllm-project/vllm/pull/71087) on 15 model/config combinations that differ from the ones in the PR description (`run_remote.sh`), and on 30 configs that are built without loading a model (`config_sweep.py`).

The method: write down what the line must show for each config before running (`expectations.tsv`), start `vllm serve` once per config and keep the server log, then compare the logged JSON with the expectations (`check.sh`).

## Configs and why they were selected

Each config adds something that no other config covers. All are served with `--gpu-memory-utilization 0.6`, and the generative ones with `--max-model-len 4096`. The exact commands are in `run_remote.sh`, and each run writes its command to `<config>.cmd`.

| Config | Model and arguments | Why |
|---|---|---|
| `c01_fp8` | `Qwen/Qwen3-32B-FP8` | A quantized checkpoint of a real, large model. |
| `c02_eagle3` | `Qwen/Qwen3-32B-FP8` with the draft `RedHatAI/Qwen3-32B-speculator.eagle3` | A draft model from a separate checkpoint, in the speculators format. The method is not passed, so it must be resolved from the checkpoint (vLLM requires K for this speculator). This is the draft vs target case that motivated the feature (e.g. the RoPE base of vllm#61231). |
| `c03_dspark` | `Qwen/Qwen3-4B` with the draft `RedHatAI/Qwen3-4B-speculator.dspark` | A second speculator family with a different K convention. |
| `c04_ngram` | `Qwen/Qwen3-0.6B` with ngram speculation | Speculative decoding without a draft model. The line must not invent a draft. |
| `c05_dsv3_tp2_ep` | `inference-optimization/DeepSeek-V3-3.4B-A3.0B-small` with TP=2 and expert parallel | MLA attention, MoE and expert parallel in one model. |
| `c06_moe_dp2_ep` | `inference-optimization/Qwen3-1.6B-A0.9B` with DP=2 and expert parallel | DP ranks of an MoE model with expert parallel are not independent engines, unlike the DP=2 run of the PR, which showed a DP size of 1. |
| `c07_dsv4` | `inference-optimization/DeepSeek-V4-Pro-3.7B-A3.4B-small` (first `DSV4-tiny-empty`, which fails to load) | The newest architecture in vLLM's CI models, with the most unusual attention and config objects. A good candidate for values that do not serialize well. |
| `c08_pooling` | `BAAI/bge-small-en-v1.5` | Not a generative model: pooling runner, encoder-only attention, float32 weights, and no `generation_config.json` in the repo. |
| `c09_flags` | `Qwen/Qwen3-0.6B` with `--generation-config vllm`, `--override-generation-config`, `--kv-cache-dtype fp8`, `--enforce-eager`, `--hf-overrides` and `--api-key` | User overrides that must be visible in the line, and a secret that must not be. |
| `c10_broken_generation_config` | A local copy of `inference-optimization/Llama-3.2-0.5B-Instruct` whose `generation_config.json` has a typo | The field case that motivated the feature, through a real server instead of a unit test. |
| `c11_mm_qwen3vl` | `Qwen/Qwen3-VL-2B-Instruct` with an image limit | A multimodal model with a vision encoder. |
| `c12_lora` | `Qwen/Qwen3-0.6B` with LoRA | LoRA wraps the linear layers after the backend table is printed. |
| `c13_ct_w4a16` | `RedHatAI/Qwen3-8B-quantized.w4a16` | A compressed-tensors checkpoint with a 4-bit kernel. |
| `c14_hybrid_granite` | `ibm-granite/granite-4.0-h-tiny` | A hybrid Mamba and attention model with MoE. |
| `c15_pp2` | `Qwen/Qwen3-0.6B` with PP=2 | Each pipeline stage holds only some of the layers. |

## Expectations

`expectations.tsv` holds one expectation per line as a `jq` expression over the logged JSON. The current version was written on 2026-12-08 before running, for the line that logs a fixed list of settings. The expectations of the earlier generic version are in git history. `check.sh` adds four checks on the whole server log: exactly one line, the server started, no warning from the new code, and strict JSON (no `Infinity` or `NaN`).

## How to run

```bash
make run RUN_ID=run1        # syncs, then starts all configs on the GPU host (asynchronous)
make wait RUN_ID=run1       # blocks until the run is done
make fetch-results RUN_ID=run1
make check RUN_ID=run1      # writes results/run1/comparison.md
make sweep RUN_ID=sweep1    # config-only sweep of the earlier generic version, see FINDINGS.md
```

Use a new `RUN_ID` for every attempt. Server logs are kept in `results/<RUN_ID>/` (git-ignored) and on the host under `~/experiments/resolved_config_log/results/`.

Runtime: 15 startups took 11 minutes in total once models and kernels were cached (the first run with downloads and compilation took about 15 minutes for 10 configs). The sweep takes a few minutes.

## Results

See `FINDINGS.md`.
