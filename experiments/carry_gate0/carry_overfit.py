"""Bug check for the DFlash carry training path, without the extraction server.

A few samples, teacher-forced verifier features (HF Qwen3-4B). Every slot of
NUM_BLOCKS blocks is carried, with memory rows built from the main sequence
itself, so the carry of slot s is the verifier's prediction for it (a leak):
  oracle: one-hot of the true token (SPECULATORS_CARRY_ORACLE=1)
  leak:   top-k of the target distribution itself
  mask:   carry_top_k=0 (same anchors, mask tokens)
Each mode trains on NUM_TRAIN samples for STEPS steps and reports the carried
slots' accuracy on NUM_HELDOUT held-out samples. If the carry reaches the right
slots, oracle and leak reach acc_carried ~1 far faster than mask.
  python carry_overfit.py <drafter_dir> <prepared_dir> <mode>
"""

import os
import sys

import datasets
import torch
from speculators.models.dflash.core import DFlashDraftModel
from transformers import AutoModelForCausalLM

VERIFIER = "Qwen/Qwen3-4B"
NUM_BLOCKS = 64
STEPS = 200
NUM_TRAIN = 16
NUM_HELDOUT = 4
LR = 1e-4


def main(drafter_dir: str, data_dir: str, mode: str) -> None:
    batches = load_batches(data_dir, NUM_TRAIN + NUM_HELDOUT)
    train = batches[:NUM_TRAIN]
    heldout = batches[NUM_TRAIN:]
    model = DFlashDraftModel.from_pretrained(
        drafter_dir, t2d=None, d2t=None, verifier=VERIFIER
    ).cuda()
    model.config.carry_top_k = 0 if mode == "mask" else 8
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    for step in range(STEPS):
        metrics = train_step(model, opt, train[step % NUM_TRAIN])
        if step % 20 == 0 or step == STEPS - 1:
            acc = heldout_acc(model, heldout)
            print(
                f"mode={mode} step={step} {fmt(metrics)} heldout_acc_carried={acc:.3f}",
                flush=True,
            )


@torch.no_grad()
def heldout_acc(model, batches: list[dict]) -> float:
    """Copying a one-hot carry generalizes, memorizing the samples does not."""
    accs = []
    for batch in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, metrics = model(**batch, max_anchors=NUM_BLOCKS)
        accs.append(float(metrics["carry/acc_carried"]))
    return sum(accs) / len(accs)


def train_step(model, opt, batch: dict) -> dict:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, metrics = model(**batch, max_anchors=NUM_BLOCKS)
    loss.backward()
    opt.step()
    opt.zero_grad()
    return {"loss": loss.detach(), **metrics}


def fmt(metrics: dict) -> str:
    keys = ["loss", "carry/acc_carried", "carry/acc_rest", "carry/n_carried"]
    keys += ["carry/topk_hit", "carry/top1_hit"]
    return " ".join(f"{k}={float(metrics[k]):.3f}" for k in keys if k in metrics)


def load_batches(data_dir: str, n: int) -> list[dict]:
    rows = datasets.load_from_disk(data_dir).select(range(n))
    verifier = AutoModelForCausalLM.from_pretrained(
        VERIFIER, torch_dtype=torch.bfloat16
    ).cuda()
    batches = [load_batch(verifier, row) for row in rows]
    del verifier
    torch.cuda.empty_cache()
    return batches


@torch.no_grad()
def load_batch(verifier, row: dict) -> dict:
    input_ids = torch.tensor(row["input_ids"]).cuda()[None]
    loss_mask = torch.tensor(row["loss_mask"]).cuda()[None].long()
    hs = verifier_hidden_states(verifier, input_ids)
    t = input_ids.shape[1]
    aux = torch.cat([hs[i] for i in (2, 10, 18, 26, 34)], dim=-1)
    final = hs[-1]  # pre-norm final hidden state, as --include-last-layer
    anchors, positions = memory_rows(loss_mask, t)
    memory = torch.cat([aux[0, positions], final[0, positions]], dim=-1)
    return {
        "hidden_states": aux,
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "verifier_last_hidden_states": final,
        "document_ids": torch.zeros_like(input_ids),
        "position_ids": torch.arange(t, device="cuda")[None],
        "memory_hidden_states": memory[None],
        "memory_positions": positions[None],
        "memory_anchors": anchors,
    }


def verifier_hidden_states(verifier, input_ids: torch.Tensor) -> tuple:
    pre_norm = []  # HF's last hidden state is normed: take the norm's input
    hook = verifier.model.norm.register_forward_hook(
        lambda m, i, o: pre_norm.append(i[0])
    )
    out = verifier.model(input_ids=input_ids, output_hidden_states=True)
    hook.remove()
    return tuple(h.float() for h in out.hidden_states[:-1] + (pre_norm[0],))


def memory_rows(loss_mask: torch.Tensor, t: int) -> tuple:
    """NUM_BLOCKS trainable anchors, each with rows at anchor + j, j=0..14:
    the main-sequence row at anchor + j predicts slot j + 1."""
    trainable = torch.nonzero(loss_mask[0, : t - 16]).flatten()
    pick = torch.linspace(0, trainable.numel() - 1, NUM_BLOCKS).long()
    anchors = trainable[pick].unique()
    j = torch.arange(15, device=anchors.device)
    positions = (anchors[:, None] + j).flatten()
    return anchors.repeat_interleave(15), positions


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(*sys.argv[1:4])
