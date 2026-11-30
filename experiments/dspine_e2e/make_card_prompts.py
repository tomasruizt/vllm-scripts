"""Write the benchmarks of the DSpine Qwen3.8-27B model card as chat prompts (first turn only).

GSM8K, MATH-500, HumanEval, MBPP (sanitized, MBPP paper prompt as in SpecForge) and MT-Bench,
N seeded random prompts each. The card does not publish its harness, so the prompt format is
the plain question as one user message.
Usage: python make_card_prompts.py <out.jsonl> [N]
"""

import json
import random
import sys
import urllib.request

from datasets import load_dataset

MT_BENCH = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"


def main(out: str, n: int = 80) -> None:
    sources = dict(gsm8k=gsm8k(), math500=math500(), humaneval=humaneval(), mbpp=mbpp(),
                   mtbench=mtbench())
    with open(out, "w") as f:
        for cat, prompts in sources.items():
            for text in random.Random(0).sample(prompts, min(n, len(prompts))):
                f.write(json.dumps(dict(category=cat, messages=[dict(role="user", content=text)])) + "\n")


def gsm8k() -> list[str]:
    return [r["question"] for r in load_dataset("openai/gsm8k", "main", split="test")]


def math500() -> list[str]:
    return [r["problem"] for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]


def humaneval() -> list[str]:
    return [r["prompt"] for r in load_dataset("openai/openai_humaneval", split="test")]


def mbpp() -> list[str]:
    rows = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    return [mbpp_prompt(r["prompt"], r["test_list"]) for r in rows]


def mbpp_prompt(text: str, tests: list[str]) -> str:
    tests_str = "\n".join(tests)
    return (f"You are an expert Python programmer, and here is your task: {text} "
            f"Your code should pass these tests:\n\n{tests_str}\n\n[BEGIN]\n")


def mtbench() -> list[str]:
    lines = urllib.request.urlopen(MT_BENCH).read().decode().splitlines()
    return [json.loads(line)["turns"][0] for line in lines]


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
