"""Decode the prepared samples into text prompts for the plain-prefill baseline (vllm bench serve custom dataset)."""

import json
import sys

from datasets import load_from_disk
from transformers import AutoTokenizer


def main(data_dir: str, model: str, out_path: str) -> None:
    ds = load_from_disk(data_dir)
    tok = AutoTokenizer.from_pretrained(model)
    lengths = [len(ids) for ids in ds["input_ids"]]
    with open(out_path, "w") as f:
        for ids in ds["input_ids"]:
            f.write(json.dumps({"prompt": tok.decode(ids)}) + "\n")
    print(f"samples={len(lengths)} mean_len={sum(lengths) / len(lengths):.0f} total_tokens={sum(lengths)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
