"""Detached jobs report how they ended, remote.mk drives them (REMOTE=local), prepare_tree() reuses builds."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

BENCHMARKING = Path(__file__).resolve().parents[1]
JOB = BENCHMARKING / "job.sh"
FAST = os.environ | {"JOB_POLL_S": "0.1"}


class JobTests(unittest.TestCase):
    def test_wait_reports_exit_code(self) -> None:
        with TemporaryDirectory() as directory:
            job("start", directory, "--", "bash", "-c", "echo ran; exit 3")
            result = job("wait", directory, "10", check=False)
            self.assertEqual(result.returncode, 1)
            self.assertIn("DONE exit=3 ", result.stdout)
            self.assertIn("ran", (Path(directory) / "job.log").read_text())
            self.assertEqual(job("start", directory, "--", "true", check=False).returncode, 1)  # one job per directory

    def test_wait_detects_a_job_that_died_without_status(self) -> None:
        with TemporaryDirectory() as directory:
            job("start", directory, "--", "sleep", "30")
            os.kill(int((Path(directory) / "job.pid").read_text()), 9)
            result = job("wait", directory, "10", check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("DIED without status", result.stdout)

    def test_stop_terminates_the_process_group_and_records_status(self) -> None:
        with TemporaryDirectory() as directory:
            job("start", directory, "--", "bash", "-c", "sleep 30 & wait")
            self.assertIn("RUNNING", job("status", directory).stdout)
            job("stop", directory)
            result = job("wait", directory, "10", check=False)
            self.assertIn("DONE exit=143 ", result.stdout)


class RemoteMakefileTests(unittest.TestCase):
    def test_launch_wait_fetch_on_local_host(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run.sh").write_text("ls benchmarking/serve.sh > shipped.txt\nmkdir -p a/artifacts\ntouch a/artifacts/inputs.json\n")
            (root / "Makefile").write_text(f"DEPLOY_FILES := run.sh\ninclude {BENCHMARKING}/remote.mk\n")
            variables = ["REMOTE=local", f"RUN_ROOT={root}/runs", "RUN_ID=r1", "GPUS=0"]
            make(root, "launch", *variables)
            make(root, "wait", *variables)
            make(root, "fetch-results", *variables)
            fetched = root / "results/r1"
            self.assertEqual((fetched / "shipped.txt").read_text(), "benchmarking/serve.sh\n")
            self.assertTrue((fetched / "a/artifacts").is_dir())
            self.assertFalse((fetched / "a/artifacts/inputs.json").exists())
            self.assertFalse((fetched / "benchmarking").exists())
            self.assertNotEqual(make(root, "launch", *variables, check=False).returncode, 0)  # one RUN_ID per attempt


class PrepareTreeTests(unittest.TestCase):
    def test_reuses_build_outputs_unless_compiled_sources_differ(self) -> None:
        with TemporaryDirectory() as directory:
            built = Path(directory) / "built"
            git = git_repo(built)
            write(built / ".gitignore", "*.so\n")
            write(built / "csrc/k.cu", "kernel v1\n")
            write(built / "vllm/a.py", "A = 1\n")
            old = commit(git, "old")
            write(built / "vllm/a.py", "A = 2\n")
            commit(git, "python change")
            write(built / "vllm/_C.so", "binary\n")
            tree = Path(prepare_tree(built, old, Path(directory) / "trees").stdout.strip())
            self.assertEqual((tree / "vllm/a.py").read_text(), "A = 1\n")
            self.assertEqual((tree / "vllm/_C.so").read_text(), "binary\n")
            write(built / "csrc/k.cu", "kernel v2\n")
            commit(git, "kernel change")
            result = prepare_tree(built, old, Path(directory) / "trees", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("compiled sources", result.stderr)


def job(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(JOB), *args], env=FAST, check=check, capture_output=True, text=True)


def make(directory: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["make", "-s", "-C", str(directory), *args], env=FAST, check=check, capture_output=True, text=True)


def prepare_tree(built: Path, commit: str, trees: Path, check: bool = True) -> subprocess.CompletedProcess:
    script = f'source {BENCHMARKING}/serve.sh && prepare_tree "$1" "$2"'
    return subprocess.run(["bash", "-c", script, "_", str(built), commit], env=os.environ | {"TREES_DIR": str(trees)},
                          check=check, capture_output=True, text=True)


def git_repo(path: Path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)

    def git(*args: str) -> str:
        command = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t", *args]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    return git


def commit(git, message: str) -> str:
    git("add", "-A")
    git("commit", "-qm", message)
    return git("rev-parse", "HEAD")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


if __name__ == "__main__":
    unittest.main()
