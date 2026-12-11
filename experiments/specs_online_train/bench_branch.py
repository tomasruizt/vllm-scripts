"""Loader alone (no training) with the speculators code on PYTHONPATH (e.g. PR #1523): steady tok/s to the GPU.

Builds the train loader exactly as `speculators.train` does (offline FileTransfer source, 16 workers, prefetch 4),
with --loader-slots N (0 is main's DataLoader). The epoch's batches are repeated so the run is much longer than the
prefetch buffer, and each batch is copied to the GPU and synchronized, as at the start of a training step.
Usage: bench_branch.py <data> <hs_dir> <out.json> <loader_slots> [max_s]
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # as the trainer, before torch import
    os.environ.setdefault(_var, "1")

import json
import sys
from pathlib import Path

import torch
from hs_connectors import FileTransfer

from bench_loader import HIDDEN, NUM_TARGET_LAYERS, REPEATS, TOTAL_SEQ_LEN, CpuSampler, consume, copy_to_gpu, steady_rate
from speculators.train.dataloader import create_train_val_loaders


def main(data: str, hs_dir: str, out: str, loader_slots: int, max_s: float = 60) -> None:
    if os.environ.get("INIT_CUDA") == "1":
        torch.cuda.init()
    loader = train_loader(data, hs_dir, loader_slots)
    cpu = CpuSampler()
    fingerprints: dict[str, list[int]] = {}
    arrivals = consume(iter(loader), debug_copy if os.environ.get("DEBUG_COPY") else copy_to_gpu, max_s, fingerprints)
    cpu.stop()
    result = {"loader_slots": loader_slots, **steady_rate(arrivals, skip=min(32, len(arrivals) // 3)), **cpu.summary(), "arrivals": arrivals,
              "fingerprints": fingerprints}
    Path(out).write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k not in ("arrivals", "fingerprints")})


def debug_copy(batch: dict) -> dict:
    """copy_to_gpu, one tensor at a time, naming the tensor that fails."""
    gpu = {}
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            continue
        try:
            gpu[k] = v.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
        except Exception:
            print(f"copy failed: {k} {tuple(v.shape)} {v.dtype} pinned={v.is_pinned()} ptr={v.data_ptr():#x}", flush=True)
            raise
    print(f"copied {len(gpu)} tensors", flush=True)
    return gpu


def train_loader(data: str, hs_dir: str, loader_slots: int):
    loader, _ = create_train_val_loaders(
        data_path=data, total_seq_len=TOTAL_SEQ_LEN, hidden_states_dtype=torch.bfloat16,
        transfer=FileTransfer(Path(hs_dir)), vllm_endpoint="", on_missing="raise",
        verifier_name_or_path="Qwen/Qwen3-8B", request_timeout=None, max_retries=0,
        generation_validation_retries=0, max_consecutive_generation_failures=0, hidden_size=HIDDEN,
        num_target_layers=NUM_TARGET_LAYERS, num_workers=16, prefetch_factor=4, preprocess=None,
        train_data_ratio=0.99, loader_slots=loader_slots)
    sampler = loader.batch_sampler
    sampler._cached_generated_batches = (sampler.epoch, sampler._generate_batches(sampler.epoch) * REPEATS)
    return loader


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]), *(float(x) for x in a[4:]))
