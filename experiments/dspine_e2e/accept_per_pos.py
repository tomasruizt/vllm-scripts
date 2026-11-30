"""Per-position draft acceptance of DSpine on SPEED-Bench qualitative, per category.

Sampling: the target's defaults (generation_config.json) or greedy. Adaptive verification off, so every one of the K drafts is verified and
the per-position counts are not censored. Writes one row per (category, position).
"""

import argparse
import json
import os
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM  # noqa: E402

DRAFT = "tencent/Qwen3.8-27B-DSpine-b16"
DRAFT_REV = "260a6c23070ca873ff1a5f33b7119ac3f6a245ee"
PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"


def main() -> None:
    args = parse_args()
    by_cat = load_prompts(args.prompts)
    llm = make_llm(args)
    for sampling in args.samplings:
        run_sampling(llm, by_cat, sampling, args)


def run_sampling(llm: LLM, by_cat: dict, sampling: str, args) -> None:
    """sampling: 'default' (model generation_config.json) or 'greedy' (temperature 0)."""
    params = llm.get_default_sampling_params()
    params.max_tokens = args.max_tokens
    if sampling == "greedy":
        params.temperature = 0.0
    print(f"sampling={sampling} params: {params}", flush=True)
    results = [run_category(llm, params, cat, prompts, sampling, args) for cat, prompts in by_cat.items()]
    write_jsonl(args.out.format(sampling=sampling), [r for rows, _ in results for r in rows])
    write_jsonl(args.out.format(sampling=sampling).replace(".jsonl", "-requests.jsonl"),
                [r for _, reqs in results for r in reqs])


def run_category(llm: LLM, params, cat: str, prompts: list, sampling: str, args) -> tuple[list, list]:
    kwargs = {"enable_thinking": args.thinking}
    before = read_counts(llm)
    outputs = llm.chat(prompts, params, chat_template_kwargs=kwargs, use_tqdm=False)
    after = read_counts(llm)
    drafts = after["drafts"] - before["drafts"]
    accepted = [a - b for a, b in zip(after["per_pos"], before["per_pos"])]
    out_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    al = 1 + sum(accepted) / drafts
    print(f"{sampling} {cat}: n={len(prompts)} drafts={drafts} AL={al:.3f} out_toks={out_toks}", flush=True)
    meta = dict(category=cat, k=args.num_spec_tokens, thinking=args.thinking, sampling=sampling, av=args.av,
                draft_sample_method=args.draft_sample_method, target=args.target)
    rows = [dict(meta, n_prompts=len(prompts), drafts=drafts, output_tokens=out_toks, pos=i + 1, accepted=n)
            for i, n in enumerate(accepted)]
    return rows, [dict(meta, **request_row(o)) for o in outputs]


def request_row(output) -> dict:
    out = output.outputs[0]
    m = getattr(out, "spec_decode_metrics", None)
    return dict(request_id=output.request_id, output_tokens=len(out.token_ids), finish_reason=out.finish_reason,
                histogram=list(m.histogram) if m else None, num_draft_tokens=m.num_draft_tokens if m else None,
                per_step_accepted=list(m.per_step_accepted) if m else None,
                per_step_verified=list(m.per_step_verified) if m else None)


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def read_counts(llm: LLM) -> dict:
    metrics = {m.name: m for m in llm.get_metrics()}
    k = llm.llm_engine.vllm_config.speculative_config.num_speculative_tokens
    drafts = metrics.get("vllm:spec_decode_num_drafts")
    per_pos = metrics.get(PER_POS)
    return dict(drafts=drafts.value if drafts else 0,
                per_pos=list(per_pos.values) if per_pos else [0] * k)


def load_prompts(path: str) -> dict[str, list]:
    by_cat = defaultdict(list)
    for line in open(path):
        row = json.loads(line)
        by_cat[row["category"]].append(row["messages"])
    return dict(sorted(by_cat.items()))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True, help="may contain {sampling}")
    p.add_argument("--samplings", nargs="+", default=["default"], choices=["default", "greedy"])
    p.add_argument("--num-spec-tokens", type=int, default=15)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--draft-sample-method", default="greedy", choices=["greedy", "probabilistic"])
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--av", action="store_true", help="adaptive verification on")
    p.add_argument("--target", default="RedHatAI/Qwen3.8-27B-FP8")
    p.add_argument("--target-revision", default="014c0e0ee37f642ba10ddf48badbfd972478eae5")
    return p.parse_args()


def make_llm(args: argparse.Namespace) -> LLM:
    spec = dict(model=DRAFT, revision=DRAFT_REV, method="dflash",
                num_speculative_tokens=args.num_spec_tokens, enable_adaptive_verification=args.av,
                draft_sample_method=args.draft_sample_method)
    return LLM(model=args.target, revision=args.target_revision, dtype="bfloat16", language_model_only=True,
               max_model_len=8192, max_num_seqs=32, gpu_memory_utilization=0.9,
               enable_prefix_caching=False, generation_config="auto", seed=0,
               disable_log_stats=False, speculative_config=spec, per_request_spec_decode_metrics="detailed")


if __name__ == "__main__":
    main()
