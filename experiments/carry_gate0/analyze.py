"""Compare the drafts and the carry of each draft slot against the committed
tokens (greedy decoding, so the committed sequence is the target's own).

Per slot r (position pending + r): hit rate of the draft, of the carry's top-1
and whether the committed token is in the carry's top k, over the slots that
get a carry. Chain metrics: the accepted length of the drafts as served, and of
the drafts with carried slots replaced by the carry's top-1."""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd


def main() -> None:
    args = parse_args()
    truth = load_truth(f"{args.run_dir}/outputs.jsonl")
    rounds = load_rounds(f"{args.run_dir}/carry_log.jsonl", truth)
    slots = slot_table(rounds)
    print(f"rounds={len(rounds)} carried_slots={int(slots.is_carry.sum())}")
    print_slot_rates(slots)
    print_chain_metrics(rounds)
    slots.to_parquet(f"{args.run_dir}/slots.parquet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    return p.parse_args()


def load_truth(path: str) -> dict[str, tuple[str, list[int], int]]:
    """request_id -> (dataset, prompt + output token ids, prompt length)."""
    truth = {}
    for line in open(path):
        r = json.loads(line)
        seq = r["prompt_token_ids"] + r["output_token_ids"]
        truth[r["request_id"]] = (r["dataset"], seq, len(r["prompt_token_ids"]))
    return truth


def load_rounds(path: str, truth: dict) -> list[dict]:
    """Decode steps of real requests, joined with their committed tokens. The
    worker's request ids carry a suffix after the engine's id."""
    rounds = []
    for line in open(path):
        r = json.loads(line)
        key = match_request(r["req_id"], truth)
        if key is None:
            continue
        dataset, seq, prompt_len = truth[key]
        r.update(dataset=dataset, seq=seq, prompt_len=prompt_len)
        rounds.append(r)
    return rounds


def match_request(req_id: str, truth: dict) -> str | None:
    if req_id in truth:
        return req_id
    head = req_id.rsplit("-", 1)[0]
    return head if head in truth else None


def slot_table(rounds: list[dict]) -> pd.DataFrame:
    rows = [row for r in rounds for row in round_slots(r)]
    return pd.DataFrame(rows)


def round_slots(r: dict) -> list[dict]:
    seq = r["seq"]
    m = r["pending_pos"]
    out = []
    for i, draft in enumerate(r["drafts"]):
        pos = m + 1 + i
        if pos >= len(seq):
            break
        target = seq[pos]
        carry_ids = r["carry_ids"][i]
        out.append(
            {
                "dataset": r["dataset"],
                "slot": i + 1,
                "num_rejected": r["num_rejected"],
                "is_carry": bool(r["is_carry"][i]),
                "draft_hit": draft == target,
                "carry_hit": carry_ids[0] == target,
                "carry_topk_hit": target in carry_ids,
                "carry_p1": r["carry_probs"][i][0],
            }
        )
    return out


def print_slot_rates(slots: pd.DataFrame) -> None:
    carried = slots[slots.is_carry]
    table = carried.groupby("slot").agg(
        n=("draft_hit", "size"),
        draft=("draft_hit", "mean"),
        carry_top1=("carry_hit", "mean"),
        carry_topk=("carry_topk_hit", "mean"),
        carry_only=("carry_hit", lambda s: (s & ~carried.loc[s.index, "draft_hit"]).mean()),
        draft_only=("draft_hit", lambda s: (s & ~carried.loc[s.index, "carry_hit"]).mean()),
    )
    print("\nCarried slots, hit rate vs committed token:")
    print(table.round(3).to_string())
    by_ds = carried.groupby("dataset")[["draft_hit", "carry_hit", "carry_topk_hit"]].mean()
    print("\nBy dataset (carried slots):")
    print(by_ds.round(3).to_string())


def print_chain_metrics(rounds: list[dict]) -> None:
    stats = defaultdict(list)
    for r in rounds:
        served, substituted, oracle = chain_lengths(r)
        if served is None:
            continue
        stats[r["dataset"]].append((served, substituted, oracle, r["num_rejected"] > 0))
    print("\nAccepted length per round (1 + accepted drafts), rounds after a rejection:")
    for ds, vals in sorted(stats.items()):
        a = np.array([v[:3] for v in vals if v[3]], dtype=float) + 1
        print(
            f"{ds}: n={len(a)} served={a[:, 0].mean():.3f} "
            f"carry_substituted={a[:, 1].mean():.3f} per_slot_oracle={a[:, 2].mean():.3f}"
        )


def chain_lengths(r: dict) -> tuple[int | None, int, int]:
    """Leading matches of the drafts, of the drafts with carried slots replaced
    by the carry's top-1, and of a per-slot oracle that picks whichever is
    right. None if the request ended inside this block."""
    seq = r["seq"]
    m = r["pending_pos"]
    k = len(r["drafts"])
    if m + k >= len(seq):
        return None, 0, 0
    targets = seq[m + 1 : m + 1 + k]
    carry_top1 = [ids[0] for ids in r["carry_ids"]]
    substituted = [c if is_c else d for d, c, is_c in zip(r["drafts"], carry_top1, r["is_carry"])]
    oracle = [
        t if (d == t or (is_c and c == t)) else -1
        for d, c, is_c, t in zip(r["drafts"], carry_top1, r["is_carry"], targets)
    ]
    return leading(r["drafts"], targets), leading(substituted, targets), leading(oracle, targets)


def leading(tokens: list[int], targets: list[int]) -> int:
    n = 0
    for t, g in zip(tokens, targets):
        if t != g:
            break
        n += 1
    return n


if __name__ == "__main__":
    main()
