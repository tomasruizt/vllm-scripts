"""Robustness cases from the review of PR #66792 (2026-11-25): rows that miss the tiers (top-k
above 256 with grammar masks, a forced or biased token, deep cuts, one row with a huge k),
plus large plain k and batches above the per-launch row cap. Built on real Qwen3.6 rows
(V248k). Main's Triton kernel ("triton", the installed vLLM) vs. kernel files loaded as
modules (vr_ab.py), the order rotated per pass, fastest of the passes, exact check.

Usage: python robust_bench.py OUT.jsonl --logits-file ROWS.pt --kernel head=A.py --kernel fix=B.py
       [--passes 3] [--cases grammar_k300 ...]
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from vr_ab import HERE, load_module, parse_kernel, stub_cuda_module

Case = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def main() -> None:
    args = parse_args()
    stub_cuda_module()
    bench = load_module("benchmark_topk_topp", HERE / "bench_fixed/benchmark_topk_topp.py")
    impls = {"triton": main_triton(bench)} | dict(map(load_kernel, args.kernel))
    rows = torch.load(args.logits_file).float().cuda()
    names = args.cases or list(CASES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for name in names:
            for record in run_case(bench, impls, name, rows, args.passes):
                out.write(json.dumps(record) + "\n")
                out.flush()
                print(record, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--logits-file", required=True)
    parser.add_argument("--kernel", action="append", default=[], help="NAME=PATH")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--cases", nargs="+", choices=list(CASES))
    return parser.parse_args()


def main_triton(bench) -> Callable:
    """Main's kernel, with the host-side hint that the model runner passes."""
    func = bench.IMPLEMENTATIONS["triton"]

    def call(logits, k, p):
        vocab = logits.shape[1]
        no_k = torch.ones_like(p, dtype=torch.bool) if k is None else k >= vocab
        hint = p is not None and bool((no_k & (p < 1)).any())
        return func(logits, k, p, has_topp_only_rows=hint)

    return call


def load_kernel(arg: str) -> tuple[str, Callable]:
    name, path = parse_kernel(arg)
    module = load_module(f"vllm.v1.sample.ops.topk_topp_triton_{name}", Path(path))
    return name, module.apply_top_k_top_p_triton


def run_case(bench, impls: dict, name: str, rows: torch.Tensor, passes: int) -> list[dict]:
    torch.manual_seed(0)
    logits, k, p = CASES[name](rows)
    exact = {impl: check(func, logits, k, p) for impl, func in impls.items()}
    order = list(impls)
    best: dict[str, float] = {}
    for i in range(passes):
        for impl in order[i % len(order) :] + order[: i % len(order)]:
            times = bench.bench_gpu_time(impls[impl], logits, k, p, 3, 10)
            best[impl] = min(best.get(impl, float("inf")), min(times) * 1000)
    batch = logits.shape[0]
    return [dict(case=name, batch=batch, impl=impl, us=best[impl], **exact[impl]) for impl in order]


def check(func: Callable, logits: torch.Tensor, k, p, chunk: int = 512) -> dict:
    """Kept set vs. the exact FP64 reference, by row chunks (the reference sorts in FP64)."""
    actual = func(logits.clone(), k, p)
    mismatched = 0
    worst_tv = 0.0
    for s in range(0, logits.shape[0], chunk):
        part = slice(s, s + chunk)
        ref = exact_reference(logits[part], rows_of(k, part), rows_of(p, part))
        mismatched += int((ref.isfinite() != actual[part].isfinite()).any(-1).sum())
        tv = (ref.softmax(-1) - actual[part].softmax(-1)).abs().sum(-1).max().item() / 2
        worst_tv = max(worst_tv, tv)
    return dict(rows_mismatched=mismatched, max_tv=worst_tv)


def exact_reference(logits: torch.Tensor, k, p) -> torch.Tensor:
    """Exactly k tokens in (logit desc, index asc) order, then the smallest prefix with mass
    >= p, in FP64. Kept tokens keep their logit (finfo.min ones too)."""
    values, order = logits.double().sort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(logits.shape[1], device=logits.device)
    keep = ranks < (logits.shape[1] if k is None else k[:, None])
    if p is not None:
        probs = values.masked_fill(~keep, -float("inf")).softmax(dim=-1)
        before = probs.cumsum(dim=-1) - probs
        keep = keep & ((before < p[:, None]) | (p[:, None] >= 1))
    kept = torch.empty_like(keep).scatter_(1, order, keep)
    return logits.masked_fill(~kept, -float("inf"))


def rows_of(t: torch.Tensor | None, part: slice) -> torch.Tensor | None:
    return None if t is None else t[part]


# Cases: real rows tiled to the batch, then modified.


def tiled(rows: torch.Tensor, batch: int) -> torch.Tensor:
    return rows.repeat(-(-batch // rows.shape[0]), 1)[:batch].contiguous()


def full(batch: int, value, dtype=torch.float32) -> torch.Tensor:
    return torch.full((batch,), value, dtype=dtype, device="cuda")


def ks(batch: int, value: int) -> torch.Tensor:
    return full(batch, value, torch.int32)


def grammar(rows, batch: int, allowed: torch.Tensor, fill: float = -float("inf")):
    """Keep `allowed[i]` random tokens of row i (a structured-output mask)."""
    logits = tiled(rows, batch)
    rank = torch.rand_like(logits).argsort(-1).argsort(-1)
    return logits.masked_fill(rank >= allowed[:, None], fill)


def forced(rows, batch: int, value: float, add: bool = False):
    logits = tiled(rows, batch)
    token = torch.randint(0, logits.shape[1], (batch, 1), device="cuda")
    new = logits.gather(1, token) + value if add else torch.full_like(token, value, dtype=logits.dtype)
    return logits.scatter(1, token, new)


def deep(rows, batch: int, k: int, gap: float):
    """The best logit `gap` nats above the k-th (a confident step)."""
    logits = tiled(rows, batch)
    kth = logits.topk(k, dim=-1).values[:, -1:]
    best = logits.max(-1, keepdim=True)
    return logits.scatter(1, best.indices, torch.maximum(best.values, kth + gap))


def one_huge_k(rows, batch: int):
    k = ks(batch, 20)
    k[0] = rows.shape[1] - 1
    return tiled(rows, batch), k, full(batch, 0.95)


def allowed(batch: int, lo: int, hi: int) -> torch.Tensor:
    return torch.randint(lo, hi + 1, (batch,), device="cuda")


CASES: dict[str, Callable[[torch.Tensor], Case]] = {
    "grammar_k300": lambda r: (grammar(r, 64, allowed(64, 50, 257)), ks(64, 300), None),
    "grammar_k500_p95": lambda r: (grammar(r, 256, allowed(256, 200, 200)), ks(256, 500), full(256, 0.95)),
    "grammar_k20_p95": lambda r: (grammar(r, 256, allowed(256, 200, 200)), ks(256, 20), full(256, 0.95)),
    "finfo_min_k300": lambda r: (grammar(r, 64, allowed(64, 200, 200), torch.finfo(torch.float32).min), ks(64, 300), None),
    "bias100_k1000": lambda r: (forced(r, 64, 100.0, add=True), ks(64, 1000), None),
    "forced_k1000": lambda r: (forced(r, 256, 1e9), ks(256, 1000), None),
    "forced_k1000_p95": lambda r: (forced(r, 64, 1e9), ks(64, 1000), full(64, 0.95)),
    "deep20_k1000_p95": lambda r: (deep(r, 64, 1000, 20.0), ks(64, 1000), full(64, 0.95)),
    "deep40_k1000": lambda r: (deep(r, 64, 1000, 40.0), ks(64, 1000), None),
    "one_huge_k_b256": lambda r: one_huge_k(r, 256),
    "real_k300_b256": lambda r: (tiled(r, 256), ks(256, 300), None),
    "real_k1000_b256": lambda r: (tiled(r, 256), ks(256, 1000), None),
    "real_k5000_b256": lambda r: (tiled(r, 256), ks(256, 5000), None),
    "real_k1000_p95_b256": lambda r: (tiled(r, 256), ks(256, 1000), full(256, 0.95)),
    "real_topp_b64": lambda r: (tiled(r, 64), None, full(64, 0.95)),
    "real_topp_b256": lambda r: (tiled(r, 256), None, full(256, 0.95)),
    "real_topp_b2048": lambda r: (tiled(r, 2048), None, full(2048, 0.95)),
    "real_topk_topp_b2048": lambda r: (tiled(r, 2048), ks(2048, 20), full(2048, 0.95)),
    "real_topp_b4096": lambda r: (tiled(r, 4096), None, full(4096, 0.95)),
    "real_topk_topp_b8192": lambda r: (tiled(r, 8192), ks(8192, 20), full(8192, 0.95)),
}  # fmt: skip


if __name__ == "__main__":
    main()
