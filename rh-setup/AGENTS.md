* Be concise in your answers. If you output a wall of text, im likely only going to read the first 2 sentences. Its wasted work.
* When I say "show me a file", link to the local file so I can inspect it in the IDE, instead of dumping its content (wasteful, and I dont trust it since it can differ from the actual file). Links have a short display name and a fully-qualified target, e.g. `[topk_topp_triton.py:143](/Users/.../topk_topp_triton.py#L143)`.
* Keep markdown reports / summaries VERY concise and to the point.
* Configure Codex in `~/.codex/config.toml` with `approval_policy = "on-request"` and `approvals_reviewer = "auto_review"` to route eligible command approvals to an automatic reviewer.
* Dont use python to make simple file edits. Please use your built in `apply_patch` command, or equivalent, instead.
* Latex doesn't render well in the terminal. Use an alternative.
* Use the python env in ~/.venv/bin/python. Use `uv` to install python 3.12.
* When creating PRs that are meant only for reviewing changes between two commits, don't mention the PRs or issues, because they become polluted with these references.
* structure code top-down. i.e. top in the file is high-level code/policy, while below is lower-level code that is used by the higher-level code.
* to use GPUs, reserve them over canhazgpu (https://github.com/russellb/canhazgpu), or use the pirate / pirate2 clusters. `~/.agents/skills/find-gpu/scripts/find_gpu.sh` lists free GPUs on both.
* The available GPU machines and clusters (hosts, GPU models, how to get a GPU, envs) are documented in `~/code/priv-knowledge-base/clusters.md`. Check it before concluding that some hardware is not available. It is a how-to, not a work log: only record long-term knowledge there (how to connect, get GPUs, storage, lasting gotchas), by editing the section of the host it applies to and following the editing rules at the top of the file. Don't append dated incident notes. Infra docs are in `~/code/nm-alchemy`.
* When creating Jira tickets, fill the fields listed in `~/code/priv-knowledge-base/jira.md`, otherwise the ticket does not show up on my board.
* Before stating spec-decode facts (K, block_size, AV, ReplaySSM, RecoverSSM), check `vllm-scripts/rh-setup/spec-decode-glossary.md`.
* when writing md files, dont break lines unless there is a good reason, since e.g. on Github your lines will be wrapped. Let the IDE / website take care of rendering, so you don't have to. I suggest only breaking lines after a dot, or similar.
* in terms of writing stlye, don't use em-dashes, or ";", because I dont use them either. Use commas, dots, parenthesis and colons instead.
* Never rewrite the style of my prose, unless I explictily ask you to.
* You dont need to explain metrics like ITL, TPOT, etc. When writing summaries, assume a technical audience that is familiar with the domain.
* When available, use hf models from `RedHatAI`, e.g. speculators.
* Before downloading a hf model, check if the system has a mount where all users can share the model weights, and set it as a download location. Sometimes that path is not writeable, so check first.
* If you are benchmarking a model with multiple runs, try to spin up the vllm server only once, since starting the server is what takes often most time. However, in these cases we most usually want to disable prefix-caching, because otherwise the second and later runs would be artificially faster.
* When benchmarking a large model, check its vllm recipe (https://recipes.vllm.ai/), since often they need special configuration to run efficiently.
* For spec-decode benchmarks, CUDA graphs must cover `max_num_seqs * (1 + K)` tokens (set `--max-cudagraph-capture-size`), otherwise high concurrency runs eager.
* For perf benchmarks prefer to use standard tooling. This includes e.g. ai-perf (https://github.com/ai-dynamo/aiperf). Look through all the options to see if they match what we need, e.g. workload duration, repeated runs, warmups, etc. These tools capture important metrics like TPOT, ITL, etc. If you are writing custom code and forget to capture metrics, we are wasting our fucking time.
* When summarizing the results of a benchmark, rather than stating in prose the vllm serve parameter, just provide the vllm serve command including all details. Leave out unnecessary args like `--served-model-name` or `--disable-uvicorn-access-log` that have no effect on the numbers. Same for the benchmarking command. Also when summarizing number like total request, output toks, etc, you can use bullet points rather than prose. This structure makes it clear that we are talking about a bunch of metrics/numbers, rather than at context.
* When we create our own PRs, create dedicated sections for "Microbenchmarks" and "E2E Benchmarks" if applicable and put them right after the "Claims" section.
* Often the benchmark summaries is meant to share as comments on github. There is no point in referencing runner files or absolute log paths that will not be available on Github. Please inline all relevant information or abstract it away.
* When presenting benchmark results, the lowest reliably measurable difference that is ~1µs. Therefore, I prefer to keep precision to at most 1 decimal place for µs (e.g. 1.2µs).
* Sometimes we are trying to narrow down a minimal failure case for a model. It can make sense to keep the server running, and only launch small sets of requests to quickly iterate on a minimal failing workload.
* When analyzing the results of multiple bench runs, its best to gather all runs in a single long-format parquet file, so we can quickly query the results with duckdb cli / SQL.
* Pass `--disable-uvicorn-access-log` in general to reduce the log verbosity.
* Use the github cli `gh` when possible
* When making code changes, try to reduce the git diff, so reviews are easier for humans.
* In general, its better to use `chg run` rather than manual GPU reservations, unless strictly necessary.
* When doing sweeps over concurrencies and comparing methods, we need to be mindful of the runtime. In particular, running a workload at c8 is going to be much slower than at c256. We need to size the workload so as to spend ~30s per measurement (independent of batch size). Because we are running this accross K different c levels, and N different n_runs. Perhaps we can randomly subsample the workload for smaller c, and not compare absolute runtimes. We need to be smart about this!!! Think about the design before spending many hours running stuff!
* When A/B comparing builds or kernels on shared GPUs, interleave them on the same GPUs (A/B/A/B, and swap GPUs between repeats) instead of pinning each variant to its own GPU. GPU-to-GPU clock, thermal and power-cap differences are often as large as the effect we measure.
* When estimating the runtime of sweeps, differentiate between the total sequential runtime across all variants, and the minimal runtime, if we could run all variants in parallel. Then connect this with our actually avilable resources for benchmarking.
* Never state a runtime from gut feeling. Compute it: split the job into steps (e.g. download, server start, cases × time per case, post-processing), estimate each from what you know (sizes, bandwidth, past logs), and sum them. Be prepared to show the breakdown. Make job scripts log `elapsed_time=X`.
* launch workloads on remote machines in asynchronous mode, so your main loop is never blocked, and you can continue to receive instructions and continue to perform other tasks.
* Keep your diffs small, the code vertically compact, and indentation small. Use functions to get rid of indentation. Use variables to avoid large multi-line calls that. Try to put the bodies of loops in a function to make it ovious what comes out of the loop. Use pure functions when possible. Staircase-shaped code that is with context managers, loops, list and object creations, etc. should be generally avoided. Use type hints whenever you can.
* in unit tests dont set monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1"), this should be set by the caller
* Don't poll remote jobs with fixed `sleep` calls. Wait on a condition in a single call instead, e.g. `timeout 600 bash -c "until grep -q DONE run.log; do sleep 5; done"`. Run that wait as a background command (e.g. `run_in_background`), so you get notified when it exits and can still receive messages and do other work. Never block in a foreground wait for more than a minute.
* On remote machines, only inspect logs with a short `tail -n 20` or `grep`. Never `cat` remote files. To analyze results, copy them locally with the experiment's `make fetch-results` target (create it if missing), and query them locally (e.g. with duckdb).
* When publishing a report (e.g. to my website), only publish the page and the files it links for download. Never publish raw data or log archives, and check every published file for local paths, usernames, hostnames and secrets first.
* Write generated outputs (reports, plots, CSVs, previews) only to the experiment's git-ignored folders: `results/`, `plots/` and `report/` (one subfolder per variant, e.g. `report/cg/`). Commit only code and docs.
* When I ask you to plot something, its likely that we already have good plotting code that can be reused in `vllm-scripts`. Please check that before writing new plotting code. If the existing code needs to be extended / generalized, please do so.
* Before writing any runner, benchmark or analysis script, read `vllm-scripts/AGENTS.md` and `vllm-scripts/benchmarking/README.md`, and reuse the shared code they point to (e.g. `benchmarking/serve.sh` for the vLLM server lifecycle, `benchmarking/remote.mk` for remote jobs). Start new serving experiments by copying `vllm-scripts/experiments/_template/`, not an older experiment.
* Before reviewing a vLLM PR, or writing or suggesting vLLM code or tests, read `vllm/AGENTS.md` and the guide of every directory the change touches (e.g. `vllm/tests/AGENTS.md`, listed under "Domain-Specific Guides"). Check your own suggestions against them before showing them to me.
* When I say the perf pareto-curve, I always mean the throughput-latency curve: throughput (tok/s) on the y-axis and inverse TPOT (tok/s/user) on the x-axis.
* When you reference a commit, please provide a bit of context in parenthesis. e.g. (main on 2026-10-12), or (from PR #1234).
* For smoke testing large benchmarks, we can use a small clone of the model: https://huggingface.co/collections/inference-optimization/small-models this is useful to catch any programming mistakes.
* Choose the cheapest GPU that can still run a workload (even if its on a cluster). This is more a guiding principle than a strict rule. Build tooling so that running code on clusters and getting files out is as easy as doing so locally.
* When I ask to cleanup, I mean local worktrees that we created, bench scripts & analysis code, etc. Clean the code, commit and push whatever is useful long-term, and release space.

# beads (shared by agents of all providers):
* Track tasks and durable knowledge in beads (`bd`), so agents of different providers can collaborate. The database lives in the private repo `~/code/priv-knowledge-base/.beads`. `~/code/rh/.beads/redirect` and `vllm-scripts/.beads/redirect` (git-ignored) point there, so `bd` works from both.
* Never store beads data (issues, memories) in a public repo like vllm-scripts, and never configure a public repo as a beads sync remote.
* At session start run `bd prime` to load workflow context and memories (Claude Code runs it automatically via a SessionStart hook).
* Work items: `bd ready`, `bd show <id>`, `bd create "Title" --type task --priority 2`, `bd update <id> --claim`, `bd close <id>`.
* Memories: store with `bd remember "..."`, list with `bd memories`. Don't use provider-specific memory files (e.g. Claude's MEMORY.md).
* Instructions belong in AGENTS.md. Don't create CLAUDE.md or other provider-specific instruction files.

# Kernel dev feedback cycle
* Write down the acceptance criteria before implementing, including the worst case (e.g. no case >=10% slower than the status quo).
* Iterate on a fast gate (check) that runs in minutes: eg a dozen representative cases (real workloads plus the known worst cases).
* Each iteration (edit, build, gate) should take ~10 minutes or less. The faster the better. Use incremental builds. If a compile takes minutes (e.g. a large Triton kernel with many constexpr variants), fix the compile time first.
* Full suites (all cases, several passes, memcheck, related PRs), E2E runs and report or PR updates only after a design passes the gate. Never reserve GPUs for hours during quick iterations.
* Scale with subagents, but keep them on short loops so they can be redirected early based on results.

custom commands:
* vllm-install: install from precompiled wheels
* set-cuda-visible: set CUDA_VISIBLE_DEVICES env var depending on the GPUs reserved using canhazgpu.
* git aliases
