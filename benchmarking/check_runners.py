"""Reject new runner code that re-implements the vLLM server lifecycle of benchmarking/serve.sh.

Hand-written server handling cost the most GPU time in past runs: a loop that waits on /health without
checking that the server process still runs notices a crashed server only at its timeout, and a server
started with `&` or nohup outlives the job and blocks the GPU. Runners source benchmarking/serve.sh instead:
start_server() fails as soon as the server exits and stop_server() kills its process group. Remote jobs
run through benchmarking/remote.mk. Start new experiments from experiments/_template.

Usage: check_runners.py [--staged] FILE...
With --staged (the pre-commit hook), only commands that touch lines added in the git index are checked, so
old experiments do not block commits. A command whose text contains `runner-lint: allow` is skipped, give
the reason after it.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

SERVER = re.compile(r"\bvllm\s+serve\b|vllm\.entrypoints\.openai\.api_server|sglang\.launch_server")
BACKGROUND = re.compile(r"(?<![&>|])&(?![&>])|\bnohup\b|\bsetsid\b")
HEALTH = re.compile(r"/health\b")
SHELL_SUFFIXES = {".sh", ".bash", ".mk"}
ALLOW = "runner-lint: allow"


@dataclass(frozen=True)
class Command:
    first: int  # 1-based line numbers
    last: int
    text: str


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staged", action="store_true", help="check only lines added in the git index")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    problems = [p for path in args.files for p in check_file(path, args.staged)]
    print("\n".join(problems))
    if problems:
        print(f"\n{len(problems)} problem(s). Use benchmarking/serve.sh (see experiments/_template/run.sh), "
              f"or append '# {ALLOW} (reason)' if this code really must do it.", file=sys.stderr)
    sys.exit(1 if problems else 0)


def check_file(path: Path, staged: bool) -> list[str]:
    text = staged_text(path) if staged else path.read_text(errors="replace")
    added = added_lines(path) if staged else None
    commands = [c for c in commands_of(text) if added is None or any(n in added for n in range(c.first, c.last + 1))]
    shell = path.suffix in SHELL_SUFFIXES or path.name == "Makefile"
    return [f"{path}:{c.first}: {message}\n    {c.text.strip()[:160]}" for c in commands for message in problems_of(c.text, shell)]


def problems_of(text: str, shell: bool) -> list[str]:
    """Messages for one logical command. Background servers are only detected in shell code."""
    if ALLOW in text:
        return []
    problems = []
    if HEALTH.search(text):
        problems.append("waits on /health: start_server() in benchmarking/serve.sh waits and fails fast when the server dies")
    if shell and SERVER.search(text) and BACKGROUND.search(strip_comment(text)):
        problems.append("starts a server in the background: use start_server() and stop_server() from benchmarking/serve.sh")
    return problems


def commands_of(text: str) -> list[Command]:
    """Join lines continued with a trailing backslash into one logical command."""
    commands = []
    lines = text.splitlines()
    first = 0
    while first < len(lines):
        last = first
        while lines[last].rstrip().endswith("\\") and last + 1 < len(lines):
            last += 1
        commands.append(Command(first + 1, last + 1, "\n".join(lines[first:last + 1])))
        first = last + 1
    return commands


def strip_comment(text: str) -> str:
    return "\n".join(re.sub(r"(^|\s)#.*$", "", line) for line in text.splitlines())


def staged_text(path: Path) -> str:
    return git("show", f":{path}")


def added_lines(path: Path) -> set[int]:
    """Line numbers of the staged version that the index adds relative to HEAD (all lines of a new file)."""
    added = set()
    for match in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", git("diff", "--cached", "-U0", "--no-color", "--", str(path)), re.M):
        start = int(match[1])
        added.update(range(start, start + int(match[2] or 1)))
    return added


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


if __name__ == "__main__":
    main()
