"""Prototype: trainer DataLoader whose workers pack hidden states straight into pinned shared-memory slots.

Stock path per 3.2 GB batch: worker packs into a fresh zeroed buffer, torch moves it into a new shared-memory
segment for the queue, the main process's single pin-memory thread copies it into pinned memory. Here the main
process allocates a few shared-memory slots once and pins them (cudaHostRegister). Workers pack the big tensors
into a free slot and send back only its index. A slot is freed once its copy to the GPU has finished.

`install()` swaps speculators' _setup_dataloader() for this loader (used by train_jsonl.py when SLOT_LOADER=1).
"""

import functools
import itertools
import multiprocessing as mp
import os
import queue
import threading
from collections.abc import Iterator

import torch
from torch.utils.data import DataLoader

import speculators.train.data as spec_data
import speculators.train.dataloader as spec_dataloader
from speculators.train.dataloader import _worker_init_fn, identity_fn
from speculators.train.distributed import get_dp_rank, get_dp_size
from speculators.train.distributed_batch_sampler import MultipackDistributedBatchSamplerV2

HIDDEN = 4096
NUM_TARGET_LAYERS = 5
SLOT_KEYS = {"hidden_states": NUM_TARGET_LAYERS * HIDDEN, "verifier_last_hidden_states": HIDDEN}  # key -> row width
TRAIN_SLOTS = 16
VAL_SLOTS = 4


def install() -> None:
    calls = itertools.count()
    spec_dataloader._setup_dataloader = functools.partial(setup_slot_dataloader, calls=calls)


def setup_slot_dataloader(dataset, total_seq_len: int, num_workers: int = 12, prefetch_factor: int | None = 4,
                          max_batches: int | None = None, seed: int = 0, pin_device: bool = True,
                          calls: Iterator[int] = iter(())) -> "SlotLoader":
    """Same signature and sampler as speculators' _setup_dataloader(), first call is train, later ones val."""
    sampler = MultipackDistributedBatchSamplerV2(batch_max_length=total_seq_len, lengths=dataset.approx_lengths,
                                                 num_replicas=get_dp_size(), rank=get_dp_rank(), seed=seed,
                                                 max_batches=max_batches)
    num_slots = TRAIN_SLOTS if next(calls) == 0 else VAL_SLOTS
    return SlotLoader(dataset, sampler, total_seq_len, num_workers, prefetch_factor, num_slots)


class SlotLoader:
    """Stands in for the trainer's DataLoader: same len(), batch_sampler and batch dict, big tensors in slots."""

    def __init__(self, dataset, batch_sampler, seq_len: int, workers: int, prefetch: int | None, num_slots: int):
        self.batch_sampler = batch_sampler
        self.slots = [{k: pinned_shared((seq_len, width)) for k, width in SLOT_KEYS.items()} for _ in range(num_slots)]
        self.free = mp.get_context("spawn").Queue()
        for i in range(num_slots):
            self.free.put(i)
        self.copied: queue.Queue = queue.Queue()  # (CUDA event after the slot's copy, slot) -> freed by a thread
        threading.Thread(target=self._free_copied_slots, daemon=True).start()
        init = functools.partial(slot_worker_init, slots=self.slots, free=self.free)
        # Out of order: a worker waiting for a free slot must not stall batches that other workers finished.
        self.loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=workers, prefetch_factor=prefetch,
                                 pin_memory=False, collate_fn=identity_fn, persistent_workers=True,
                                 multiprocessing_context="spawn", worker_init_fn=init, in_order=False)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[dict]:
        for batch in self.loader:
            slot = batch.pop("slot")
            try:
                yield {**batch, **{k: v.unsqueeze(0) for k, v in self.slots[slot].items()}}
            finally:
                # The trainer asks for the next batch (or drops the iterator) only after it queued this batch's
                # copy to the GPU, so an event recorded now completes once that copy is done.
                event = torch.cuda.Event()
                event.record()
                self.copied.put((event, slot))

    def _free_copied_slots(self) -> None:
        while True:
            event, slot = self.copied.get()
            event.synchronize()
            self.free.put(slot)


def pinned_shared(shape: tuple[int, ...]) -> torch.Tensor:
    t = torch.empty(shape, dtype=torch.bfloat16).share_memory_()
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
    assert int(err) == 0, f"cudaHostRegister failed: {err}"
    return t


def slot_worker_init(worker_id: int, slots: list[dict], free) -> None:
    """Runs in each worker: make the dataset's batch packing write the big tensors into a free slot."""
    _worker_init_fn(worker_id, pin_device=False)
    torch.set_num_threads(int(os.environ.get("PACK_THREADS", "1")))  # intra-op threads for packing into the slot
    spec_data._pad_samples = functools.partial(pad_into_slot, slots=slots, free=free)


def pad_into_slot(batch: list[dict], max_len: int, dtype: torch.dtype, slots: list[dict], free) -> dict:
    """Like speculators' _pad_samples(), but the slot keys go into a free pinned slot (only the tail is zeroed)."""
    slot = free.get()
    collated: dict = {"slot": slot}
    for key in batch[0]:
        if key == "lengths":
            collated[key] = torch.cat([s[key] for s in batch], dim=0)
            continue
        first = batch[0][key]
        in_slot = key in SLOT_KEYS
        buffer_dtype = dtype if "hidden_states" in key else first.dtype
        out = slots[slot][key] if in_slot else torch.zeros((max_len, *first.shape[1:]), dtype=buffer_dtype)
        offset = fill_rows(out, [s[key] for s in batch], max_len)
        if in_slot:
            out[offset:].zero_()
            collated[key] = torch.empty(0)  # the main process maps the slot itself
        else:
            collated[key] = out.unsqueeze(0)
    return collated


def fill_rows(out: torch.Tensor, tensors: list[torch.Tensor], max_len: int) -> int:
    offset = 0
    for tensor in tensors:
        num_rows = min(tensor.shape[0], max_len - offset)
        out[offset:offset + num_rows] = tensor[:num_rows]
        offset += num_rows
        if offset == max_len:
            break
    return offset
