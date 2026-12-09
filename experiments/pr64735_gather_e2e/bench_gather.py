"""Microbench: scatter (main) vs gather (PR #64735) decode grouping in the GLM sparse indexer."""
import torch
from torch.cuda import CUDAGraph


def main() -> None:
    print("B,lmax,N,impl,eager_us,graph_us")
    for b in [1, 16, 96, 256]:
        for impl in ["scatter", "gather", "gather_hoisted"]:
            bench_case(b, 6, impl)


def bench_case(b: int, lmax: int, impl: str) -> None:
    inputs = make_inputs(b, lmax)
    fn = lambda: run_layer(impl, inputs, lmax)  # noqa: E731
    eager = time_eager(fn)
    graph = time_graph(fn)
    print(f"{b},{lmax},{inputs['n']},{impl},{eager:.1f},{graph:.1f}")


def make_inputs(b: int, lmax: int) -> dict:
    lens = torch.randint(1, lmax + 1, (b,), device="cuda")
    n = b * lmax  # graph-padded token budget
    dev = "cuda"
    return dict(
        n=n,
        lens=lens,
        k=torch.randn(n, 128, device=dev, dtype=torch.bfloat16),
        gate=torch.randn(n, 32, device=dev),
        slot=torch.arange(n, device=dev),
        pos=torch.arange(n, device=dev),
        tail=torch.arange(n, device=dev),
        hoisted=build_gather(lens, lmax),
    )


def run_layer(impl: str, x: dict, lmax: int) -> list[torch.Tensor]:
    tensors = [(x["k"], 0), (x["gate"], 0), (x["slot"], -1), (x["pos"].to(torch.int32), -1), (x["tail"], -1)]
    b = x["lens"].shape[0]
    if impl == "scatter":
        idx = build_scatter(x["lens"], b, x["n"])
        return [scatter(t, p, b, lmax, idx) for t, p in tensors]
    idx = x["hoisted"] if impl == "gather_hoisted" else build_gather(x["lens"], lmax)
    return [gather(t, p, idx) for t, p in tensors]


def time_eager(fn, iters: int = 200) -> float:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def time_graph(fn, iters: int = 200) -> float:
    fn()
    torch.cuda.synchronize()
    g = CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return time_eager(g.replay, iters)


# --- main (scatter) ---
def build_scatter(decode_lens, num_requests, n):
    device = decode_lens.device
    dl = decode_lens.to(torch.int64)
    graph_padding = n - dl.sum()
    dl_with_dummy = torch.cat((dl, graph_padding.reshape(1)))
    req_id = torch.repeat_interleave(
        torch.arange(num_requests + 1, device=device, dtype=torch.int64), dl_with_dummy, output_size=n
    )
    req_starts = torch.cumsum(torch.cat([torch.zeros(1, device=device, dtype=torch.int64), dl_with_dummy[:-1]]), dim=0)
    starts = torch.repeat_interleave(req_starts, dl_with_dummy, output_size=n)
    intra = torch.arange(n, device=device, dtype=torch.int64) - starts
    intra = torch.where(req_id == num_requests, 0, intra)
    return req_id, intra


def scatter(tokens, pad_value, num_requests, lmax, scatter_indices):
    req_id, intra = scatter_indices
    out = torch.full((num_requests + 1, lmax, *tokens.shape[1:]), pad_value, dtype=tokens.dtype, device=tokens.device)
    out[req_id, intra] = tokens
    return out[:num_requests]


# --- PR (gather) ---
def build_gather(decode_lens, lmax):
    dl = decode_lens.to(torch.int64)
    starts = dl.cumsum(0) - dl
    columns = torch.arange(lmax, device=dl.device)
    indices = starts[:, None] + columns[None, :]
    valid = columns[None, :] < dl[:, None]
    indices = torch.where(valid, indices, 0)
    return indices, valid


def gather(tokens, pad_value, gather_indices):
    indices, valid = gather_indices
    if tokens.shape[0] == 0:
        return tokens.new_full((*indices.shape, *tokens.shape[1:]), pad_value)
    mask = valid.reshape(*valid.shape, *([1] * (tokens.ndim - 1)))
    return torch.where(mask, tokens[indices], pad_value)


if __name__ == "__main__":
    main()
