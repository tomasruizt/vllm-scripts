"""Randomized exactness check of a top-k/top-p kernel file against an FP64 reference.

Each case draws a row source (real Qwen3.6 rows, Zipf, Gaussian, bf16 ties, grammar masks with
-inf or finfo.min, forced or biased tokens, constant rows, NaN), a batch size (1 to 5000, so
some calls run in several launch pairs), per-row k (none, small, tier-sized, large, vocab - 1,
above vocab) and per-row p (none, 0.1 to 0.9999, 1), and checks every row as the kernel tests
do: the kept set is a prefix of the (logit desc, index asc) order, exactly min(k, finite)
without top-p, and the top-p count within the FP64 mass bounds (1e-7). NaN orders as -inf.
Also replays some cases through a CUDA graph.

Usage: python fuzz_check.py KERNEL.py OUT.jsonl --logits-file ROWS.pt [--cases 400] [--seed 0]
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import torch


def main() -> None:
    args = parse_args()
    kernel = load(Path(args.kernel)).apply_top_k_top_p_triton
    real = torch.load(args.logits_file).float().cuda()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    failures = 0
    with open(args.output, "w") as out:
        for i in range(args.cases):
            record = run_case(kernel, real, rng, i)
            failures += not record["ok"]
            out.write(json.dumps(record) + "\n")
            if not record["ok"]:
                print("FAIL", record, flush=True)
    print(f"cases={args.cases} failures={failures}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel")
    parser.add_argument("output")
    parser.add_argument("--logits-file", required=True)
    parser.add_argument("--cases", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load(path: Path):
    spec = importlib.util.spec_from_file_location("kernel_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_case(kernel, real: torch.Tensor, rng: random.Random, i: int) -> dict:
    source_kind = rng.choice(SOURCES)
    batch = rng.choice([1, 3, 8, 17, 64, 130, 256, 1000, 2048, 4100, 5000] if source_kind != "nan" else [1, 8, 64])
    vocab = real.shape[1] if source_kind.startswith("real") else rng.choice([1000, 32000, 65537, 131072, 151936, 248320])
    if batch * vocab > 6e8:
        batch = max(1, int(6e8 // vocab))
    logits = make_logits(source_kind, batch, vocab, real, rng)
    k_kind, p_kind = rng.choice(K_KINDS), rng.choice(P_KINDS)
    k, p = make_k(k_kind, batch, vocab, rng), make_p(p_kind, batch, rng)
    if k is None and p is None:
        p = torch.full((batch,), 0.9, device="cuda")
        p_kind = "fixed"
    graph = batch <= 256 and rng.random() < 0.15
    actual = run_graph(kernel, logits, k, p) if graph else kernel(logits.clone(), k, p)
    bad = bad_rows(logits, actual, k, p)
    return dict(case=i, source=source_kind, batch=batch, vocab=vocab, k=k_kind, p=p_kind, graph=graph,
                bad_rows=len(bad), first_bad=bad[:5], max_mass_err=max([b["mass_err"] for b in bad], default=0.0), ok=not bad)


SOURCES = ["real", "real_forced", "real_bias", "real_grammar", "real_finfo", "zipf", "normal", "bf16", "constant", "grammar", "nan"]
K_KINDS = ["none", "small", "tier", "large", "huge", "mixed", "above"]
P_KINDS = ["none", "low", "mid", "high", "extreme", "mixed", "one"]


def make_logits(kind: str, batch: int, vocab: int, real: torch.Tensor, rng: random.Random) -> torch.Tensor:
    if kind.startswith("real"):
        logits = real.repeat(-(-batch // real.shape[0]), 1)[:batch].contiguous()
    elif kind == "zipf":
        base = -1.1 * torch.arange(1, vocab + 1, device="cuda").float().log()
        logits = base[torch.rand(batch, vocab, device="cuda").argsort(-1)]
    elif kind == "constant":
        logits = torch.full((batch, vocab), rng.choice([0.0, -3.5, 7.0]), device="cuda")
    else:
        logits = torch.randn(batch, vocab, device="cuda") * rng.choice([1.0, 4.0, 10.0])
    if kind == "bf16":
        logits = logits.bfloat16().float()
    rows = torch.arange(batch, device="cuda")
    token = torch.randint(0, vocab, (batch,), device="cuda")
    if kind == "real_forced":
        logits[rows, token] = 1e9
    if kind == "real_bias":
        logits[rows, token] += 100.0
    if kind in ("real_grammar", "grammar", "real_finfo"):
        allowed = torch.randint(1, rng.choice([20, 300, 3000]), (batch, 1), device="cuda")
        rank = torch.rand(batch, vocab, device="cuda").argsort(-1).argsort(-1)
        fill = torch.finfo(torch.float32).min if kind == "real_finfo" else -float("inf")
        logits = logits.masked_fill(rank >= allowed, fill)
    if kind == "nan":
        logits[:, torch.randint(0, vocab, (rng.choice([1, 5, 50]),), device="cuda")] = float("nan")
    return logits


def make_k(kind: str, batch: int, vocab: int, rng: random.Random):
    def rand(lo, hi):
        return torch.randint(lo, max(lo + 1, hi), (batch,), device="cuda", dtype=torch.int32)
    if kind == "none":
        return None
    if kind == "small":
        return rand(1, 33)
    if kind == "tier":
        return rand(1, 257)
    if kind == "large":
        return rand(257, min(vocab, 20000))
    if kind == "huge":
        return rand(max(1, vocab - 50), vocab)
    if kind == "above":
        return torch.full((batch,), vocab + 5, device="cuda", dtype=torch.int32)
    k = rand(1, vocab + 1)
    k[torch.rand(batch, device="cuda") < 0.3] = vocab
    return k


def make_p(kind: str, batch: int, rng: random.Random):
    def rand(lo, hi):
        return lo + (hi - lo) * torch.rand(batch, device="cuda")
    if kind == "none":
        return None
    if kind == "low":
        return rand(0.01, 0.3)
    if kind == "mid":
        return rand(0.3, 0.95)
    if kind == "high":
        return rand(0.95, 0.999)
    if kind == "extreme":
        return rand(0.999, 0.99999)
    if kind == "one":
        return torch.ones(batch, device="cuda")
    p = rand(0.05, 1.0)
    p[torch.rand(batch, device="cuda") < 0.3] = 1.0
    return p


def run_graph(kernel, logits, k, p) -> torch.Tensor:
    buf = logits.clone()
    kernel(buf, k, p)  # warm up outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(buf, k, p)
    buf.copy_(logits)
    graph.replay()
    torch.cuda.synchronize()
    return buf.clone()


def bad_rows(source: torch.Tensor, actual: torch.Tensor, k, p, chunk: int = 256) -> list[dict]:
    bad = []
    for s in range(0, source.shape[0], chunk):
        part = slice(s, s + chunk)
        rows = check(source[part], actual[part], None if k is None else k[part], None if p is None else p[part])
        bad += [dict(row=s + r["row"], **{x: y for x, y in r.items() if x != "row"}) for r in rows]
    return bad


def check(source, actual, k, p) -> list[dict]:
    """Rows that break the exact contract of the kernel tests' _assert_exact_filter, with the
    failed criteria. NaN orders as -inf, and a NaN left in place counts as masked (as there)."""
    source, actual = (t.masked_fill(t.isnan(), -float("inf")) for t in (source, actual))
    vocab = source.shape[1]
    order = source.argsort(dim=-1, descending=True, stable=True)
    kept = actual.gather(-1, order) != -float("inf")
    count = kept.sum(-1)
    ranks = torch.arange(vocab, device=source.device)
    finite = source.isfinite().sum(-1)
    budget = finite if k is None else torch.minimum(k.long(), finite)
    fails = {
        "prefix": ~(kept == (ranks < count[:, None])).all(-1),
        "value": ~torch.where(actual != -float("inf"), actual == source, True).all(-1),
        "budget": ~((count <= budget) & ((count >= 1) | (finite == 0))),
    }
    err = torch.zeros_like(count, dtype=torch.float64)
    if p is None:
        fails["k_count"] = count != budget
    else:
        values = source.gather(-1, order).double()
        prefix = values.masked_fill(ranks >= budget[:, None], -float("inf")).softmax(-1).cumsum(-1)
        mass = prefix.gather(-1, (count - 1).clamp_min(0)[:, None]).squeeze(-1)
        previous = prefix.gather(-1, (count - 2).clamp_min(0)[:, None]).squeeze(-1)
        previous = torch.where(count <= 1, 0, previous)
        target = p.double()
        err = torch.maximum(target - mass, previous - target)  # > 0: outside the mass bounds
        within = err <= 1e-7
        fails["p_bounds"] = ~(torch.where(p >= 1, count == budget, within) | (finite == 0))
    any_fail = torch.stack(list(fails.values())).any(0)
    out = []
    for r in any_fail.nonzero().flatten().tolist():
        reasons = [name for name, f in fails.items() if f[r]]
        out.append(dict(row=r, reasons=reasons, count=int(count[r]), budget=int(budget[r]),
                        mass_err=float(err[r]), p=None if p is None else float(p[r]), k=None if k is None else int(k[r])))
    return out


if __name__ == "__main__":
    main()
