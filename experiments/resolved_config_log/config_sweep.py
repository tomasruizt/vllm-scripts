"""Builds the resolved config line for many configs without loading a model, and
flags values the line cannot show well.

Only `VllmConfig` is built (config files are fetched, no weights), so the backends
are left empty. Usage: python config_sweep.py <out_dir>
"""

import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import regex as re

from vllm.config import StructuredOutputsConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.resolved_config import _HIDDEN_FIELDS, _SENSITIVE_ARG_FIELDS, resolved_config_json

QWEN_SMALL = {"model": "Qwen/Qwen3-0.6B", "max_model_len": 4096}
SECRETS = ("SECRET", "987654321")
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000}

CASES: list[tuple[str, dict[str, Any]]] = [
    ("q_ct_w4a16", {"model": "RedHatAI/Qwen3-8B-quantized.w4a16", "max_model_len": 4096}),
    ("q_ct_fp8_dynamic", {"model": "RedHatAI/Qwen3-8B-FP8-dynamic", "max_model_len": 4096}),
    ("q_ct_nvfp4", {"model": "RedHatAI/Qwen3-8B-NVFP4", "max_model_len": 4096}),
    ("q_awq", {"model": "Qwen/Qwen2.5-0.5B-Instruct-AWQ", "max_model_len": 4096}),
    ("q_gptq", {"model": "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", "max_model_len": 4096}),
    ("q_modelopt_fp8", {"model": "nvidia/Llama-3.1-8B-Instruct-FP8", "max_model_len": 4096}),
    ("q_mxfp4_gpt_oss", {"model": "openai/gpt-oss-20b", "max_model_len": 4096}),
    ("q_online_fp8", {**QWEN_SMALL, "quantization": "fp8"}),
    ("mm_qwen25vl", {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "max_model_len": 4096}),
    ("mm_qwen3vl", {"model": "Qwen/Qwen3-VL-2B-Instruct", "max_model_len": 4096, "limit_mm_per_prompt": {"image": 2, "video": 0}}),
    ("encdec_whisper", {"model": "openai/whisper-tiny"}),
    ("hybrid_granite", {"model": "ibm-granite/granite-4.0-h-tiny", "max_model_len": 4096}),
    ("mamba", {"model": "state-spaces/mamba-130m-hf"}),
    ("hybrid_falcon_h1", {"model": "tiiuae/Falcon-H1-0.5B-Instruct", "max_model_len": 4096}),
    ("gemma4", {"model": "inference-optimization/gemma-4-1B-0.8B-tiny", "max_model_len": 4096}),
    ("pooling_reranker", {"model": "BAAI/bge-reranker-base"}),
    ("lora", {**QWEN_SMALL, "enable_lora": True, "max_lora_rank": 16, "max_loras": 2}),
    ("kv_transfer", {**QWEN_SMALL, "kv_transfer_config": {"kv_connector": "NixlConnector", "kv_role": "kv_both"}}),
    ("kv_events", {**QWEN_SMALL, "kv_events_config": {"enable_kv_cache_events": True, "publisher": "zmq"}}),
    ("reasoning_structured", {**QWEN_SMALL, "reasoning_parser": "qwen3", "structured_outputs_config": StructuredOutputsConfig(backend="xgrammar")}),
    ("pp2", {**QWEN_SMALL, "pipeline_parallel_size": 2, "distributed_executor_backend": "mp"}),
    ("yarn_long", {**QWEN_SMALL, "max_model_len": 131072, "hf_overrides": {"rope_parameters": YARN, "max_position_embeddings": 131072}}),
    ("compilation", {**QWEN_SMALL, "compilation_config": {"cudagraph_mode": "PIECEWISE"}}),
    ("offload_no_caching", {**QWEN_SMALL, "cpu_offload_gb": 1, "enable_prefix_caching": False, "enable_chunked_prefill": False}),
    ("watermark", {**QWEN_SMALL, "watermark_config": {"key": 987654321}}),
    ("names_seed", {**QWEN_SMALL, "served_model_name": ["a", "b"], "seed": 7, "hf_token": "hf_SECRET_token"}),
    ("spec_mtp_dsv3", {"model": "inference-optimization/DeepSeek-V3-0.86B-MTP", "max_model_len": 4096, "speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}),
    ("spec_mtp_glm", {"model": "inference-optimization/GLM-4.7-Flash-0.82B-MTP", "max_model_len": 4096, "speculative_config": {"method": "mtp", "num_speculative_tokens": 2}}),
    ("spec_dflash", {"model": "Qwen/Qwen3-4B", "max_model_len": 4096, "speculative_config": {"model": "z-lab/Qwen3-4B-DFlash-b16", "num_speculative_tokens": 15}}),
    ("spec_draft_model", {"model": "Qwen/Qwen3-4B", "max_model_len": 4096, "speculative_config": {"model": "Qwen/Qwen3-0.6B", "method": "draft_model", "num_speculative_tokens": 4}}),
]


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [check_case(name, kwargs, out_dir) for name, kwargs in CASES]
    (out_dir / "sweep.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print_table(rows)


def check_case(name: str, kwargs: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    start = time.monotonic()
    row: dict[str, Any] = {"case": name, "kwargs": redact(kwargs)}
    try:
        vllm_config = EngineArgs(**kwargs).create_engine_config()
    except Exception as e:
        return {**row, "status": "config_error", "detail": first_line(e)}
    try:
        line = resolved_config_json(vllm_config, {})
    except Exception as e:
        return {**row, "status": "SERIALIZE_ERROR", "detail": first_line(e)}
    (out_dir / f"{name}.json").write_text(line)
    logged = json.loads(line)
    findings = [*json_findings(logged), *missing_attributes(vllm_config, logged["vllm_config"])]
    status = "FINDINGS" if findings else "ok"
    seconds = round(time.monotonic() - start, 1)
    return {**row, "status": status, "bytes": len(line), "seconds": seconds, "findings": findings}


def json_findings(value: Any, path: str = "") -> list[str]:
    """Values in the logged JSON that a reader cannot use or must not see."""
    if isinstance(value, dict):
        return [f for k, v in value.items() for f in json_findings(v, f"{path}.{k}")]
    if isinstance(value, list):
        return [f for i, v in enumerate(value) for f in json_findings(v, f"{path}[{i}]")]
    if not isinstance(value, str):
        return []
    if re.fullmatch(r"<.*>", value, flags=re.S):
        return [f"default repr at {path}: {value[:120]}"]
    if any(secret in value for secret in SECRETS):
        return [f"secret at {path}"]
    if len(value) > 1000:
        return [f"long value at {path}: {len(value)} chars"]
    return []


def missing_attributes(obj: Any, logged: Any, path: str = "vllm_config") -> list[str]:
    """Public attributes of config dataclasses that are not in the logged JSON
    (the bug class of the speculators config, whose settings were not fields)."""
    is_hf_config = hasattr(obj, "to_diff_dict")  # serialized by its own to_dict()
    if is_hf_config or not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        return []
    if not isinstance(logged, dict):
        return [f"not an object at {path} ({type(obj).__name__})"]
    hidden = _HIDDEN_FIELDS | _SENSITIVE_ARG_FIELDS | {f.name for f in dataclasses.fields(obj) if not f.repr}
    attrs = {k: v for k, v in vars(obj).items() if not k.startswith("_") and k not in hidden}
    missing = sorted(k for k, v in attrs.items() if k not in logged and not callable(v))
    findings = [f"missing at {path} ({type(obj).__name__}): {missing}"] if missing else []
    for k, v in attrs.items():
        findings += missing_attributes(v, logged.get(k), f"{path}.{k}")
    return findings


def redact(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: ("***" if k in _SENSITIVE_ARG_FIELDS else v) for k, v in kwargs.items()}


def first_line(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"


def print_table(rows: list[dict[str, Any]]) -> None:
    print("| case | status | bytes | detail |")
    print("|---|---|---|---|")
    for r in rows:
        detail = r.get("detail") or "<br>".join(r.get("findings", []))
        print(f"| {r['case']} | {r['status']} | {r.get('bytes', '')} | {detail} |")


if __name__ == "__main__":
    main()
