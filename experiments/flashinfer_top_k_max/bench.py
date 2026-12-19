"""flashinfer_sample() latency with and without top_k_max.

"main" calls it as vLLM main does (per-row k, no bound). "top_k_max" passes the
bound that vLLM computes on the host (int(k_np.max())), and the host max is timed.
Arms alternate order per round on the same GPU. Writes one row per (case, arm,
round) to a long-format parquet.

    python bench.py --vllm-root /path/to/vllm --out results/bench.parquet
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

VOCABS = [151936, 248320]
BATCHES = [1, 4, 16, 64, 128, 256]
SCENARIOS = ["uniform20", "mixed", "one256", "one_disabled"]
TOP_P = 0.95


def main() -> None:
    args = parse_args()
    sys.path.append(str(args.vllm_root / "benchmarks"))
    started = time.monotonic()
    rows = [row for case in cases() for row in bench_case(*case, args.rounds)]
    df = pd.DataFrame(rows).assign(gpu=torch.cuda.get_device_name())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(f"elapsed_time={time.monotonic() - started:.0f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    return parser.parse_args()


def cases() -> list[tuple[int, int, str]]:
    return [(v, b, s) for v in VOCABS for b in BATCHES for s in SCENARIOS]


def bench_case(vocab: int, batch: int, scenario: str, rounds: int) -> list[dict]:
    from benchmark_topk_topp import bench_gpu_time, create_logits
    from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sample

    torch.manual_seed(0)
    logits = create_logits(batch, vocab)
    k_np = make_k(batch, vocab, scenario)
    k = torch.from_numpy(k_np).cuda()
    p = torch.full((batch,), TOP_P, device="cuda")
    arms = {
        "main": lambda x, k, p: flashinfer_sample(x, k, p),
        "top_k_max": lambda x, k, p: flashinfer_sample(
            x, k, p, top_k_max=int(np.max(k_np))
        ),
    }
    rows = []
    for rnd in range(rounds):
        names = list(arms) if rnd % 2 == 0 else list(arms)[::-1]
        for name in names:
            times = bench_gpu_time(arms[name], logits, k, p, 5, 50)
            case = {"vocab": vocab, "batch": batch, "scenario": scenario, "round": rnd}
            peak = peak_mib(arms[name], logits, k, p)
            row = {"arm": name, "median_ms": float(np.median(times)), "peak_mib": peak}
            rows.append(case | row)
    print(rows[-1], flush=True)
    return rows


def peak_mib(func, logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor) -> float:
    """Peak memory one call allocates beyond its input."""
    fresh = logits.clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    func(fresh, k, p)
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def make_k(batch: int, vocab: int, scenario: str) -> np.ndarray:
    k = np.full(batch, 20, dtype=np.int32)
    if scenario == "mixed":
        k = np.random.default_rng(0).integers(1, 101, batch, dtype=np.int32)
    elif scenario == "one256":
        k[0] = 256
    elif scenario == "one_disabled":
        k[0] = vocab
    return k


if __name__ == "__main__":
    main()
