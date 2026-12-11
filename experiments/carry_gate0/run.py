"""Gate 0 for SoloSpec-style carry on DFlash: greedy decoding with a DFlash
drafter while the patched vLLM (VLLM_CARRY_LOG) logs, per step, the drafts and
the verifier top-k carry for the next block. Writes the outputs so the carry and
the drafts can be compared offline against the committed tokens."""

import argparse
import json
import os
import time

from datasets import load_dataset
from vllm import LLM, SamplingParams


def main() -> None:
    args = parse_args()
    start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    carry_log = os.path.join(args.out_dir, "carry_log.jsonl")
    if os.path.exists(carry_log):  # the logger appends: a rerun must not mix executions
        os.remove(carry_log)
    os.environ["VLLM_CARRY_LOG"] = carry_log
    prompts = load_prompts(args.num_per_dataset)
    llm = make_llm(args)
    print(f"elapsed_time={time.time() - start:.0f} (engine up)", flush=True)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    conversations = [[{"role": "user", "content": p["prompt"]}] for p in prompts]
    template_kwargs = {"enable_thinking": not args.no_thinking}
    outputs = llm.chat(conversations, params, chat_template_kwargs=template_kwargs)
    write_outputs(args.out_dir, prompts, outputs)
    write_metrics(args.out_dir, llm)
    print(f"elapsed_time={time.time() - start:.0f} DONE", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="Qwen/Qwen3-4B")
    p.add_argument("--drafter", default="z-lab/Qwen3-4B-DFlash-b16")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--num-per-dataset", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def load_prompts(n: int) -> list[dict]:
    gsm8k = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    humaneval = load_dataset("openai/openai_humaneval", split="test").select(range(n))
    rows = [{"dataset": "gsm8k", "prompt": r["question"]} for r in gsm8k]
    code_prompt = "Complete the following Python function.\n\n"
    rows += [{"dataset": "humaneval", "prompt": code_prompt + r["prompt"]} for r in humaneval]
    return rows


def make_llm(args: argparse.Namespace) -> LLM:
    spec = {
        "method": "dflash",
        "model": args.drafter,
        "num_speculative_tokens": args.k,
    }
    return LLM(
        model=args.target,
        speculative_config=spec,
        max_num_seqs=args.max_num_seqs,
        max_model_len=4096,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )


def write_outputs(out_dir: str, prompts: list[dict], outputs: list) -> None:
    with open(os.path.join(out_dir, "outputs.jsonl"), "w") as f:
        for p, o in zip(prompts, outputs):
            row = {
                "request_id": o.request_id,
                "dataset": p["dataset"],
                "prompt_token_ids": o.prompt_token_ids,
                "output_token_ids": list(o.outputs[0].token_ids),
            }
            f.write(json.dumps(row) + "\n")


def write_metrics(out_dir: str, llm: LLM) -> None:
    metrics = {m.name: getattr(m, "value", getattr(m, "values", None)) for m in llm.get_metrics()}
    spec = {k: v for k, v in metrics.items() if "spec_decode" in k}
    with open(os.path.join(out_dir, "spec_metrics.json"), "w") as f:
        json.dump(spec, f, indent=1, default=str)


if __name__ == "__main__":
    main()
