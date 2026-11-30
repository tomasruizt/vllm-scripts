"""Where does the PR's Triton kernel spill on a given arch? Compiles the kernel for ARCH (e.g. 80
on any NVIDIA GPU, by overriding Triton's target; the launch then fails for a foreign arch), then
reports ptxas spill stats per compiled kernel and whether each local-memory access in the SASS sits
inside a loop (a backward branch spanning it).

Usage: TRITON_CACHE_DIR=EMPTY_DIR python spill_probe.py NEW_KERNEL.py ARCH
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import CompiledKernel

BIN = Path(triton.__file__).parent / "backends/nvidia/bin"
CASES = [(b, k, p) for b in (8, 32, 128, 2048) for k, p in ((20, 0.95), (None, 0.95), (20, None), (1000, 0.95))]


def main() -> None:
    path, arch = Path(sys.argv[1]), int(sys.argv[2])
    triton.runtime.driver.active.get_current_target = lambda: GPUTarget("cuda", arch, 32)
    CompiledKernel._init_handles = skip_load  # compile every kernel, launch none
    module = load_module(path)
    for case in CASES:
        run_case(module, *case)
    for ptx in sorted(Path(os.environ["TRITON_CACHE_DIR"]).rglob("*.ptx")):
        report(ptx, arch)


def skip_load(self) -> None:
    """A foreign-arch cubin does not load, so launches become no-ops (outputs are garbage)."""
    if self.module is None:
        self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = 1, 0, 0, 0, 1024
        self._run = lambda *args, **kwargs: None


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("topk_topp_triton_new", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(module, batch: int, k: int | None, p: float | None) -> None:
    logits = torch.randn(batch, 248320, device="cuda") * 4
    kt = None if k is None else torch.full((batch,), k, dtype=torch.int32, device="cuda")
    pt = None if p is None else torch.full((batch,), p, device="cuda")
    try:
        module.apply_top_k_top_p_triton(logits, kt, pt)
        torch.cuda.synchronize()
    except Exception as e:  # expected when ARCH is not this GPU's
        print(f"case b{batch} k{k} p{p}: {type(e).__name__}")


def report(ptx: Path, arch: int) -> None:
    cubin = ptx.with_suffix(f".sm{arch}.cubin")
    target = re.search(r"\.target (sm_\w+)", ptx.read_text()).group(1)  # e.g. sm_90a
    stats = subprocess.run([BIN / "ptxas", f"-arch={target}", "-v", str(ptx), "-o", str(cubin)],
                           capture_output=True, text=True).stderr
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", stats)
    regs = re.findall(r"Used (\d+) registers", stats)
    sass = subprocess.run([BIN / "cuobjdump", "-sass", str(cubin)], capture_output=True, text=True).stdout
    print(f"\n{ptx.parent.name}/{ptx.stem}: regs {regs}, spill stores/loads {spills}")
    for line in local_accesses(sass):
        print("  ", line)


def local_accesses(sass: str) -> list[str]:
    """LDL/STL instructions, each tagged with the loops (backward branches) that contain it."""
    insts = re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", sass)
    addr = [int(a, 16) for a, _ in insts]
    loops = [(int(m.group(1), 16), a) for a, (_, text) in zip(addr, insts)
             if (m := re.search(r"\bBRA\S*\s+(?:`\()?0x([0-9a-f]+)", text)) and int(m.group(1), 16) < a]
    out = []
    for a, (_, text) in zip(addr, insts):
        if re.search(r"\b(LDL|STL)\b", text):
            inside = [f"{lo:#x}-{hi:#x}" for lo, hi in loops if lo <= a <= hi]
            out.append(f"{a:#06x} {text.strip()[:70]}  loops: {inside or 'none'}")
    return out


if __name__ == "__main__":
    main()
