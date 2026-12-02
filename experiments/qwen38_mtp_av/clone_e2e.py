"""Greedy E2E check of MTP + adaptive verification on the small Qwen3.8-Flash-Next clone.

Run one mode per process and compare the JSON outputs afterwards.
"""

import argparse
import json
import time

from vllm import LLM, SamplingParams

MODEL = "inference-optimization/Qwen3.8-Flash-Next-0.2B-A0.2B-MTP"
TOPICS = [
    "photosynthesis", "the French revolution", "binary search", "black holes",
    "inflation", "the immune system", "TCP handshakes", "plate tectonics",
    "compound interest", "the Roman empire", "neural networks", "vaccines",
    "climate change", "quantum entanglement", "the water cycle", "democracy",
    "hash tables", "supply and demand", "DNA replication", "the printing press",
    "electric motors", "volcanoes", "public key cryptography", "the moon landing",
    "sorting algorithms", "the stock market", "antibiotics", "renewable energy",
    "garbage collection", "the Renaissance", "earthquakes", "machine translation",
]


def main() -> None:
    args = parse_args()
    start = time.time()
    llm = LLM(**engine_kwargs(args.mode, args.load_format))
    prompts = [f"Explain {t} in simple terms." for t in TOPICS]
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outputs = llm.generate(prompts, params)
    result = {
        "mode": args.mode,
        "token_ids": [list(o.outputs[0].token_ids) for o in outputs],
        "texts": [o.outputs[0].text for o in outputs],
        "spec_metrics": spec_metrics(llm),
    }
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(f"elapsed_time={time.time() - start:.0f}s")
    print("E2E_DONE", args.mode, result["spec_metrics"])


def engine_kwargs(mode: str, load_format: str) -> dict:
    kwargs = dict(
        model=MODEL,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
        seed=0,
        language_model_only=True,
        disable_log_stats=False,
        load_format=load_format,
    )
    if mode == "nospec":
        return kwargs
    spec = {"method": "mtp", "num_speculative_tokens": 3}
    if mode == "mtp_av":
        spec["enable_adaptive_verification"] = True
    return kwargs | {"speculative_config": spec}


def spec_metrics(llm: LLM) -> dict:
    names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    metrics = {}
    for m in llm.get_metrics():
        for name in names:
            if m.name == f"vllm:spec_decode_{name}":
                metrics[name] = m.value
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nospec", "mtp", "mtp_av"], required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", required=True)
    parser.add_argument("--load-format", default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    main()
