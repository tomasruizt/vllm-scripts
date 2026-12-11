# SoloSpec-style carry on DFlash (Qwen3-4B, b16)

Does a DFlash drafter trained from scratch with the verifier's top-k carry (SoloSpec) reach a higher acceptance length than the same drafter trained without it?
Results and discussion: the speculators research note [dflash-solospec-carry-from-scratch-tomasruizt.md](https://github.com/tomasruizt/speculators/blob/docs/dflash-carry-note/docs/research/method-implementations/dflash-solospec-carry-from-scratch-tomasruizt.md).

## Code

| Part | Commit |
|---|---|
| vLLM: DFlash top-k carry (`VLLM_DFLASH_CARRY_TOP_K`), carry logger (`VLLM_CARRY_LOG`), on top of the SoloSpec branch | [tomasruizt/vllm `carry-gate0`](https://github.com/tomasruizt/vllm/tree/carry-gate0) at `be5189c2bb`, base vLLM main `a43016526d` (2026-12-06) |
| Speculators: carry training on simulated rounds (`--carry-top-k`), rejection memory, extraction connector | [tomasruizt/speculators `carry-dflash`](https://github.com/tomasruizt/speculators/tree/carry-dflash) at `1cfb8bc9` |
| Experiment scripts | this folder |

## Artifacts (Hugging Face, private)

- Training data: [tomasruiz/qwen3-4b-dflash-carry-data](https://huggingface.co/datasets/tomasruiz/qwen3-4b-dflash-carry-data). Qwen3-4B responses (thinking on, generation-config sampling, `--max-tokens 3072`) to MagPie (29,076 records), GSM8K train (7,473) and UltraChat (27,696 per-turn records).
- Checkpoints: [tomasruiz/qwen3-4b-dflash-b16-carry-scratch](https://huggingface.co/tomasruiz/qwen3-4b-dflash-b16-carry-scratch), model only, as `<seed>/<arm>/<checkpoint>`:
  - `seed42-2ep/{carry,control}/{epoch1,epoch2}`: 2 epochs, seed 42.
  - `seed1-1ep/{carry,control}/{step282,epoch1}`: 1 epoch (its own LR schedule), seed 1.

## Reproduce

One 8×A100 node per arm (4 vLLM extraction engines, data parallel, plus 4 DDP trainers). Copy this folder to `~/code/carry-exp` on the node, then:

```bash
bash setup.sh   # vLLM and speculators envs at the commits above, Qwen3-4B, random-init config
# Data: download it, or regenerate it (sampling makes the responses differ run to run).
hf download --repo-type dataset tomasruiz/qwen3-4b-dflash-carry-data --local-dir data50k
#   OUT=$PWD/data50k DP=8 REGEN="magpie:40000 gsm8k:7473 ultrachat:20000" PREPARE=0 bash regen_data.sh
bash prepare_data.sh data50k   # packs to data50k/prepared (seq length 4096)

ARM=carry CARRY_TOP_K=8 nohup bash scratch.sh > scratch_carry.log 2>&1 &       # node 1
ARM=control CARRY_TOP_K=0 nohup bash scratch.sh > scratch_control.log 2>&1 &   # node 2
# Seed 1, one epoch:  ARM=carry_s1 CARRY_TOP_K=8 EPOCHS=1 EXTRA_ARGS='--seed 1' bash scratch.sh
```

`scratch.sh` calls `train_arm.sh`, which starts the extraction server and the trainers (about 6.9 s per step of 262K tokens, 2.2 h for 2 epochs on 8×A100).

Evals (K=15, greedy, 100 GSM8K test + 100 HumanEval prompts, `max_tokens` 1024), one GPU per case, `run_id:drafter_dir:carry_top_k`:

```bash
R=$PWD/runs/carry/checkpoints
CASES="s_carry_on_e1:$R/1:8 s_carry_off_e1:$R/1:0" bash evals.sh                         # thinking on
CASES="nt_carry_on_e1:$R/1:8 nt_carry_off_e1:$R/1:0" RUN_ARGS=--no-thinking GPU0=2 bash evals.sh
```

Then locally, with the `results/` dirs fetched: `python al_compare.py results/s_control_e1 results/s_carry_on_e1 results/s_carry_off_e1` (AL with a paired bootstrap CI over prompts), and `python plot_scratch.py <control train.log> <carry train.log> plots/scratch.png`.

## Other scripts

- `sweep.sh`: producer/consumer GPU split sweep (extraction engines vs trainers).
- `pair65.sh`, `gate65.sh`: the earlier fine-tuning runs from the z-lab checkpoint (without and with a learned carry gate).
- `analyze.py`, `Makefile`: gate 0, per-slot hit rates of drafts and carry on the published drafter.
- `carry_overfit.py`: bug check of the carry training path on a few samples.
- `nfs_copy.sh`, `hf_upload.sh`: move data between pirate nodes, upload the artifacts.
