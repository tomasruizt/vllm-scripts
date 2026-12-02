"""Reorder SPEED-Bench prompts so the categories alternate (high, low, mixed entropy, ...).

AIPerf then reads the file sequentially, so every cell, even a short c1 cell with ~30 requests, sees a balanced
category mix. With a global shuffle, the c1 cell of the first sweep got 58% high-entropy prompts and a lower AL.
"""

import argparse
import json
from pathlib import Path
import random


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lines = args.source.read_text().splitlines()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(interleave(lines)) + "\n")


def interleave(lines: list[str], seed: int = 42) -> list[str]:
    by_category: dict[str, list[str]] = {}
    for line in lines:
        by_category.setdefault(json.loads(line)["category"], []).append(line)
    groups = [random.Random(seed).sample(group, len(group)) for _, group in sorted(by_category.items())]
    return [line for row in zip(*groups) for line in row]  # categories have equal size (512 each)


if __name__ == "__main__":
    main()
