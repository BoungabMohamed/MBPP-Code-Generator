"""Sandboxed execution of generated code against `assert` tests.

Copied from the *frozen reward cell* of the Part A notebook (§2), so that the app judges generated code with
exactly the same harness that produced the training reward. One fresh `python -I` process per run, per-test
time limit (SIGALRM) plus a hard limit, memory/file-size limits, scrubbed environment, and results reported on
a private channel with a random nonce.

Defence in depth for model-written code, NOT a security boundary: do not expose this service with code
execution enabled to untrusted users (set ENABLE_CODE_EXECUTION=false). POSIX only (Linux, macOS, WSL).
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SandboxConfig:
    per_test_timeout_s: float = 2.0
    startup_grace_s: float = 3.0
    memory_limit_bytes: int = 512 * 1024 * 1024


SANDBOX = SandboxConfig()


# Runs inside the child process. Reads its job from stdin, reports through a private duplicate of fd 1.
_HARNESS = r"""
import json, os, resource, signal, sys

def _on_alarm(signum, frame):
    raise TimeoutError("time limit exceeded")

def main():
    job = json.loads(sys.stdin.read())
    nonce = job["nonce"]
    report = os.fdopen(os.dup(1), "w", buffering=1)      # private handle on the real stdout
    null_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(null_fd, 1)                                   # everything the candidate prints goes to /dev/null
    os.dup2(null_fd, 2)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    limit = job["memory_bytes"]
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))     # no file writes
    signal.signal(signal.SIGALRM, _on_alarm)
    timeout = job["per_test_timeout"]
    env = {"__name__": "candidate"}
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout)
        exec(compile(job["setup_code"], "<setup>", "exec"), env)
        exec(compile(job["code"], "<candidate>", "exec"), env)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report.write(f"{nonce} LOAD_ERROR {type(exc).__name__}\n")
        return
    report.write(f"{nonce} LOADED\n")
    for index, test in enumerate(job["tests"]):
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            exec(compile(test, "<test>", "exec"), env)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
            continue
        report.write(f"{nonce} PASS {index}\n")

main()
"""


@dataclass(frozen=True)
class SandboxResult:
    passed: int
    total: int
    status: str  # "ok" | "no_code" | "load_error" | "timeout" | "crash"
    detail: str = ""

    @property
    def fraction(self) -> float:
        return self.passed / self.total if self.total else 0.0


def _child_env() -> dict[str, str]:
    keep = {"PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL"}
    return {k: v for k, v in os.environ.items() if k in keep}


def run_in_sandbox(code: str, tests: Sequence[str], setup_code: str = "", cfg: SandboxConfig = SANDBOX) -> SandboxResult:
    """Execute `code` in a subprocess and count how many of `tests` pass."""
    tests = list(tests)
    if not code.strip():
        return SandboxResult(0, len(tests), "no_code")

    nonce = secrets.token_hex(16)
    job = json.dumps(
        {
            "nonce": nonce,
            "code": code,
            "tests": tests,
            "setup_code": setup_code or "",
            "per_test_timeout": cfg.per_test_timeout_s,
            "memory_bytes": cfg.memory_limit_bytes,
        }
    )
    hard_timeout = cfg.per_test_timeout_s * (len(tests) + 1) + cfg.startup_grace_s
    timed_out = False
    try:
        with tempfile.TemporaryDirectory() as workdir:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _HARNESS],
                input=job,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=hard_timeout,
                cwd=workdir,
                env=_child_env(),
            )
        stdout = proc.stdout
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out = exc.stdout or ""
        stdout = out.decode("utf-8", "replace") if isinstance(out, bytes) else out

    loaded, load_error, passed = False, None, set()
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] != nonce:
            continue  # anything without the secret nonce is ignored
        if parts[1] == "LOADED":
            loaded = True
        elif parts[1] == "LOAD_ERROR" and len(parts) >= 3:
            load_error = parts[2]
        elif parts[1] == "PASS" and len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) < len(tests):
            passed.add(int(parts[2]))

    if load_error == "TimeoutError":
        return SandboxResult(0, len(tests), "timeout", "timeout while defining the code")
    if load_error:
        return SandboxResult(0, len(tests), "load_error", load_error)
    if timed_out:
        return SandboxResult(len(passed), len(tests), "timeout", "hard time limit hit")
    if not loaded:
        return SandboxResult(0, len(tests), "crash", f"exit code {proc.returncode}")
    return SandboxResult(len(passed), len(tests), "ok")
