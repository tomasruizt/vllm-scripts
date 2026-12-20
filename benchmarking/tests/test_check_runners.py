"""The runner lint flags hand-written server lifecycles, in whole files and in staged additions only."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from benchmarking import check_runners
from benchmarking.check_runners import check_file, commands_of, problems_of

HEALTH_LOOP = 'until curl -sf localhost:$PORT/health; do sleep 5; done'
BACKGROUND_SERVER = 'vllm serve $MODEL \\\n    --port $PORT > server.log 2>&1 &'


class CheckRunnersTests(unittest.TestCase):
    def test_flags_health_waits_and_background_servers(self) -> None:
        self.assertEqual(len(problems_of(HEALTH_LOOP, shell=True)), 1)
        self.assertEqual(len(problems_of(BACKGROUND_SERVER, shell=True)), 1)
        self.assertEqual(len(problems_of("nohup python -m vllm.entrypoints.openai.api_server --model m", shell=True)), 1)
        self.assertEqual(len(problems_of('requests.get(f"{url}/health")', shell=False)), 1)

    def test_ignores_foreground_servers_redirects_and_allowed_lines(self) -> None:
        for text in ("vllm serve $MODEL > server.log 2>&1", "vllm serve m && echo ok", "vllm serve m # not & here",
                     "start_server logs $PORT --model m &> log", f"{HEALTH_LOOP}  # runner-lint: allow (probe only)"):
            self.assertEqual(problems_of(text, shell=True), [], text)
        self.assertEqual(problems_of("subprocess.Popen(['vllm', 'serve']) & mask", shell=False), [])

    def test_continuation_lines_form_one_command(self) -> None:
        commands = commands_of(f"echo a\n{BACKGROUND_SERVER}\necho b")
        self.assertEqual([(c.first, c.last) for c in commands], [(1, 1), (2, 3), (4, 4)])

    def test_whole_file_reports_line_numbers(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.sh"
            path.write_text(f"set -eu\n{BACKGROUND_SERVER}\n{HEALTH_LOOP}\n")
            problems = check_file(path, staged=False)
        self.assertEqual([p.split(": ")[0].rsplit(":", 1)[1] for p in problems], ["2", "4"])

    def test_staged_mode_checks_only_added_commands(self) -> None:
        with TemporaryDirectory() as directory:
            git = git_in(Path(directory))
            path = Path(directory) / "run.sh"
            path.write_text(f"{HEALTH_LOOP}\necho old\n")
            git("add", "run.sh")
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "old")
            path.write_text(f"{HEALTH_LOOP}\necho old\necho new\n")
            git("add", "run.sh")
            with mock.patch.object(check_runners, "git", git):
                self.assertEqual(check_file(Path("run.sh"), staged=True), [])
                path.write_text(f"{HEALTH_LOOP}\necho old\n{BACKGROUND_SERVER}\n")
                git("add", "run.sh")
                self.assertEqual(len(check_file(Path("run.sh"), staged=True)), 1)


def git_in(directory: Path):
    subprocess.run(["git", "init", "-q", str(directory)], check=True)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True, text=True).stdout
    return git


if __name__ == "__main__":
    unittest.main()
