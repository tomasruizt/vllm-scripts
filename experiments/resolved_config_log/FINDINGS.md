# Findings

## Current version: a fixed list of settings

After a review flagged that the generic version could log secrets from nested configs (Ray environment variables, loader credentials), the PR now logs only the settings of `VllmConfig.resolved_dict_summary()`, plus the checkpoint configs, the effective default sampling parameters and their source. Backends are left to the existing table.

- `run12` at 1e05d0f646: all 15 GPU configs start, and all 147 checks of the current `expectations.tsv` and `check.sh` pass. The lines are 6 to 10 KB.
- `run11` found one bug: Granite's checkpoint config holds `inf` (`time_step_limit`), which `json.dumps()` writes as a bare `Infinity`. Non-finite floats in the checkpoint configs are now written as strings.

## Earlier generic version

The sections below are about the earlier version, which wrote all of `VllmConfig` with a generic serializer. `config_sweep.py` tests that version and does not run against the current code.

All runs on 1 to 2 H100s (`RH-nm-frk-h100-01-preserve`), PR branch at a5441fc90b plus the fixes listed below, which are committed as d0eb013ae5. Server logs and comparison tables are in `results/<run>/` (git-ignored) and on the host under `~/experiments/resolved_config_log/results/`.

### Result

- `run8`: all 15 GPU configs start, and all 204 checks of `expectations.tsv` and `check.sh` pass. The lines are 17 to 37 KB.
- `sweep4`: 30 configs built without loading a model. 28 have no finding. The other two are AWQ and GPTQ, whose quantization config repr lists every quantized or skipped module (2 and 6 KB). That is real content, so I accepted it.

### Bugs in the line that the runs found

| Found in | Symptom | Cause | Fix |
|---|---|---|---|
| run1, FP8 model | `quant_config` logged as `<...Fp8Config object>` | Most quantization configs have no `__repr__()` | Objects with the default repr are written as their class name and public attributes |
| run2, EAGLE-3 draft | The draft showed no `rope_parameters` and no `max_position_embeddings`, which looks like the bug of vllm#61231 | Transformers 5 configs are dataclasses, and `SpeculatorsConfig` keeps the model settings outside its fields, so only the base fields were written | Transformers configs are written with `to_dict()`, before the dataclass case. `to_diff_dict()` was also wrong, it drops values equal to the defaults |
| sweep1, every config | `ModelConfig.runner_type`, `convert_type`, `original_max_model_len`, `model_arch_config` and others missing | `__post_init__()` sets resolved values outside the dataclass fields | Dataclasses are written from all public, non-callable instance attributes |
| run5, LoRA | 226 linear layers instead of 114 | A LoRA wrapper and its `base_layer` were both counted | Count `x` and `x.base_layer` once |
| run5, PP=2 | 14 of 28 attention layers | Only worker 0 was asked, which holds the first stage. A draft model on the last stage would have been missing | Add up the rows of the first worker of each stage |
| sweep3, online FP8 | The line was not logged (serialization error, turned into a warning) | Slotted dataclasses have no instance dict | Fall back to the fields |
| sweep3, Whisper | 109 KB line | `hf_image_processor_config` holds Whisper's mel filter matrix | Hidden, like `hf_config` |

Regression tests for the first three, the slotted case and the pipeline merge are in `tests/config/test_resolved_config.py`. Three of them fail on a5441fc90b for the reasons above (the pipeline test cannot import there).

### Expectations that were wrong, not the line

- An FP8 linear row has no weight dtype, it names the kernel (`FlashInferFp8DeepGEMMDynamicBlockScaledKernel`), like vLLM's own table.
- ngram speculation fills `draft_model_config` with a copy of the target's config. There are correctly no draft backends.
- `BAAI/bge-small-en-v1.5` runs in float16, not the checkpoint's float32. The line shows the resolved dtype.
- DP=2 on a non-MoE model shows `data_parallel_size` 1, because each rank is an independent engine. With MoE and expert parallel it shows 2.

### Configs that did not start for other reasons

- EAGLE-3 without `num_speculative_tokens`: vLLM requires it for this speculator.
- `inference-optimization/DSV4-tiny-empty`: `KeyError` in weight loading. Replaced with the DeepSeek-V4-Pro small clone.
- DP=2 MoE in run4: both engines stalled in profiling and hit the 600 s startup timeout. The same config started in under 100 s in every other run.
- Sweep: bitsandbytes is no longer supported by vLLM.
