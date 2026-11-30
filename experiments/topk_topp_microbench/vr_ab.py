"""Main's Triton kernel ("triton", from the installed vLLM) vs. kernel files loaded as modules
(e.g. the PR's, as "new"), in one process, alternating per case, on the fixed-timing harness
(bench_fixed) with the exact check. Works in images without the CUDA kernel PR (e.g. the Vera
Rubin vLLM image).

Usage: python vr_ab.py KERNELS... BENCH_ARGS...
  KERNELS: NEW_KERNEL.py (registered as "new") or NAME=KERNEL.py, e.g. head=a.py fix=b.py.
  BENCH_ARGS go to bench_fixed's CLI (--implementations triton new ...).
"""

import importlib.util
import sys
import types
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    kernels = [arg for arg in sys.argv[1:] if arg.endswith(".py")]
    stub_cuda_module()
    bench = load_module("benchmark_topk_topp", HERE / "bench_fixed/benchmark_topk_topp.py")
    for name, path in map(parse_kernel, kernels):
        module = load_module(f"vllm.v1.sample.ops.topk_topp_triton_{name}", Path(path))
        bench.IMPLEMENTATIONS[name] = module.apply_top_k_top_p_triton
    sys.argv = [sys.argv[0], *sys.argv[1 + len(kernels) :]]
    bench.main()


def parse_kernel(arg: str) -> tuple[str, str]:
    name, _, path = arg.rpartition("=")
    return name or "new", path


def stub_cuda_module() -> None:
    """bench_fixed imports the CUDA kernel PR's module, which main lacks."""
    if importlib.util.find_spec("vllm.v1.sample.ops.topk_topp_cuda") is not None:
        return
    stub = types.ModuleType("vllm.v1.sample.ops.topk_topp_cuda")
    stub.apply_top_k_top_p_cuda = None
    stub.topk_topp_cuda_available = lambda: False
    sys.modules[stub.__name__] = stub


def load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    main()
