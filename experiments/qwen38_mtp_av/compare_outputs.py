"""Compare greedy outputs of the E2E modes against the no-spec baseline."""

import json
import sys


def main() -> None:
    results = [json.load(open(path)) for path in sys.argv[1:]]
    base = results[0]
    for res in results:
        print(summary(base, res))


def summary(base: dict, res: dict) -> str:
    pairs = list(zip(base["token_ids"], res["token_ids"]))
    exact = sum(a == b for a, b in pairs)
    firsts = [first_divergence(a, b) for a, b in pairs if a != b]
    spec = res["spec_metrics"]
    acc = ""
    if spec.get("num_drafts"):
        acc_len = 1 + spec["num_accepted_tokens"] / spec["num_drafts"]
        acc = f", acceptance length {acc_len:.2f}, drafts {spec['num_drafts']:.0f}"
    return (
        f"{res['mode']}: {exact}/{len(pairs)} identical to {base['mode']}, "
        f"first divergence positions {sorted(firsts)}{acc}"
    )


def first_divergence(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


if __name__ == "__main__":
    main()
