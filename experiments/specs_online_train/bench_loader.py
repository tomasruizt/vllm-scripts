"""Trainer input pipeline alone (no training): steady tok/s from the hidden-state files to the GPU, for one config.

Builds the dataset exactly as `speculators.train` does (offline FileTransfer source), repeats the epoch's packed
batches so the run is much longer than the prefetch buffer, and drops the ramp-up batches. Modes:
  pin       DataLoader(pin_memory=True), as the trainer today: one pin-memory thread copies each batch.
  nopin     DataLoader(pin_memory=False).
  threadsK  pin_memory=False, the main process pins batches on K threads.
  slotsS    S pinned shared-memory slots (cudaHostRegister). Workers pack the big tensors straight into a free slot,
            the main process copies from the slot to the GPU and frees it. No shared-memory move, no pin copy.
With --h2d each batch is also copied to the GPU (non_blocking) and synchronized, as the trainer's step start.
Usage: bench_loader.py <data> <hs_dir> <out.json> <workers> <prefetch> <mode> <h2d 0|1> [max_s]
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # as the trainer, before torch import
    os.environ.setdefault(_var, "1")

import collections
import functools
import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import torch
from hs_connectors import FileTransfer
from torch.utils.data import DataLoader

from slots_loader import SlotLoader
from speculators.train.dataloader import _worker_init_fn, create_train_val_loaders, identity_fn

TOTAL_SEQ_LEN = int(os.environ.get("TOTAL_SEQ_LEN", "65536"))  # tokens per batch
HIDDEN = 4096
NUM_TARGET_LAYERS = 5
REPEATS = 10


def main(data: str, hs_dir: str, out: str, workers: int, prefetch: int, mode: str, h2d: bool,
         max_s: float = 90) -> None:
    dataset, batches = load_dataset(data, hs_dir)
    pipeline = make_pipeline(mode, dataset, batches, workers, prefetch)
    to_gpu = copy_to_gpu if h2d else (lambda batch: None)
    cpu = CpuSampler()
    fingerprints: dict[str, list[int]] = {}
    arrivals = consume(pipeline, to_gpu, max_s, fingerprints)
    cpu.stop()
    skip = min(2 * workers, len(arrivals) // 3)
    result = {"workers": workers, "prefetch": prefetch, "mode": mode, "h2d": h2d, **steady_rate(arrivals, skip),
              **cpu.summary(), "arrivals": arrivals, "fingerprints": fingerprints}
    Path(out).write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k not in ("arrivals", "fingerprints")})


def make_pipeline(mode: str, dataset, batches: list, workers: int, prefetch: int) -> Iterator[dict]:
    if mode in ("pin", "nopin"):
        return iter(make_loader(dataset, batches, workers, prefetch, pin=mode == "pin"))
    if mode.startswith("threads"):
        return pin_on_threads(make_loader(dataset, batches, workers, prefetch, pin=False), int(mode[7:]))
    if mode.startswith("slots"):
        return slot_pipeline(dataset, batches, workers, prefetch, int(mode[5:]))
    raise ValueError(mode)


def consume(pipeline: Iterator[dict], to_gpu: Callable[[dict], dict | None], max_s: float,
            fingerprints: dict[str, list[int]]) -> list[tuple[float, int]]:
    """(time the batch is ready on the GPU, real tokens) per batch, until max_s after the first batch.

    Also fills fingerprints (exact checksums of what reached the GPU) for the first epoch's batches, keyed by the
    batch's token ids, so modes can be compared for equal content regardless of batch order.
    """
    arrivals: list[tuple[float, int]] = []
    for batch in pipeline:
        gpu = to_gpu(batch)
        arrivals.append((time.perf_counter(), int((batch["document_ids"] >= 0).sum())))  # -1 marks padding
        key = hashlib.sha1(batch["input_ids"].numpy().tobytes()).hexdigest()
        if gpu is not None and key not in fingerprints:
            fingerprints[key] = fingerprint(gpu)
        if arrivals[-1][0] - arrivals[0][0] > max_s:
            break
    return arrivals


def copy_to_gpu(batch: dict) -> dict:
    gpu = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    torch.cuda.synchronize()
    return gpu


def fingerprint(gpu: dict) -> list[int]:
    """Exact integer checksums of the batch on the GPU: per tensor (all have TOTAL_SEQ_LEN rows), the sum and the
    row-index-weighted sum of its raw values (bf16 read as int16), so row order within the batch matters."""
    weights = torch.arange(1, TOTAL_SEQ_LEN + 1, device="cuda")
    out = []
    for k in sorted(gpu):
        t = gpu[k].reshape(TOTAL_SEQ_LEN, -1)
        raw = t.view(torch.int16) if t.dtype == torch.bfloat16 else t.long()
        rows = raw.sum(dim=1, dtype=torch.int64)
        out += [int(rows.sum()), int((rows * weights).sum())]
    return out


# ---------- dataset and the stock DataLoader ----------

def load_dataset(data: str, hs_dir: str):
    train, _ = create_train_val_loaders(
        data_path=data, total_seq_len=TOTAL_SEQ_LEN, hidden_states_dtype=torch.bfloat16,
        transfer=FileTransfer(Path(hs_dir)), vllm_endpoint="", on_missing="raise",
        verifier_name_or_path="Qwen/Qwen3-8B", request_timeout=None, max_retries=0,
        generation_validation_retries=0, max_consecutive_generation_failures=0, hidden_size=HIDDEN,
        num_target_layers=NUM_TARGET_LAYERS, num_workers=0, prefetch_factor=None, preprocess=None,
        train_data_ratio=0.99)
    return train.dataset, list(train.batch_sampler) * REPEATS


def make_loader(dataset, batches: list, workers: int, prefetch: int, pin: bool,
                init: Callable[[int], None] | None = None, in_order: bool = True) -> DataLoader:
    init = init or functools.partial(_worker_init_fn, pin_device=False)
    return DataLoader(dataset, batch_sampler=batches, num_workers=workers, prefetch_factor=prefetch,
                      pin_memory=pin, collate_fn=identity_fn, multiprocessing_context="spawn",
                      worker_init_fn=init, in_order=in_order)


# ---------- fallback: pin on K threads ----------

def pin_on_threads(loader: DataLoader, k: int) -> Iterator[dict]:
    """Pin up to k batches concurrently (pin_memory() releases the GIL during the copy), yield in order."""
    pending: collections.deque = collections.deque()
    with ThreadPoolExecutor(k) as pool:
        for batch in loader:
            pending.append(pool.submit(pin_batch, batch))
            if len(pending) >= k:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def pin_batch(batch: dict) -> dict:
    return {k: v.pin_memory() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# ---------- clean solution: pinned shared-memory slots ----------

def slot_pipeline(dataset, batches: list, workers: int, prefetch: int, num_slots: int) -> Iterator[dict]:
    """The trainer's slot loader (slots_loader.py), over the repeated batch list. Frees each slot after the copy."""
    return iter(SlotLoader(dataset, batches, TOTAL_SEQ_LEN, workers, prefetch, num_slots))


# ---------- measurement helpers ----------

def steady_rate(arrivals: list[tuple[float, int]], skip: int) -> dict:
    steady = arrivals[skip:]
    span = steady[-1][0] - steady[0][0]
    tokens = sum(n for _, n in steady[1:])
    return {"batches": len(steady), "span_s": span, "tok_s": tokens / span, "batches_s": (len(steady) - 1) / span}


class CpuSampler:
    """Mean CPU% of the main process and of all workers together, sampled every 2 s."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        main = psutil.Process()
        while not self._stop.wait(2):
            children = main.children(recursive=True)
            for p in [main, *children]:
                safe_cpu(p)
            time.sleep(1)
            self.samples.append((main.cpu_percent(None), sum(safe_cpu(p) for p in children)))

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        steady = self.samples[len(self.samples) // 3:] or self.samples
        return {"main_cpu_pct": sum(m for m, _ in steady) / len(steady),
                "workers_cpu_pct": sum(w for _, w in steady) / len(steady)}


def safe_cpu(p: psutil.Process) -> float:
    try:
        return p.cpu_percent(None)
    except psutil.Error:
        return 0.0


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]), int(a[4]), a[5], a[6] == "1", *(float(x) for x in a[7:]))
