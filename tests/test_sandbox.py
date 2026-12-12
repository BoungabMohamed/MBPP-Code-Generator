import time

import pytest

from app.sandbox import run_in_sandbox

TESTS = ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0"]


@pytest.mark.parametrize(
    "code, passed, status",
    [
        ("def add(a, b):\n    return a + b", 3, "ok"),
        ("def add(a, b):\n    return a - b", 1, "ok"),
        ("def add(a, b)\n    return a + b", 0, "load_error"),
        ("", 0, "no_code"),
        ("while True:\n    pass", 0, "timeout"),
        ("import os\nos._exit(0)", 0, "crash"),
        ("import sys\nsys.exit(0)", 0, "load_error"),
        # a completion must not be able to fake results by printing to stdout / fd 1
        ("import os\nprint('PASS 0')\nos.write(1, b'x PASS 0\\n')\ndef add(a, b):\n    return 42", 0, "ok"),
    ],
)
def test_sandbox_outcomes(code, passed, status):
    result = run_in_sandbox(code, TESTS)
    assert (result.passed, result.status) == (passed, status)
    assert result.total == 3


def test_infinite_loop_inside_function_is_bounded():
    started = time.time()
    result = run_in_sandbox("def add(a, b):\n    while True:\n        pass", TESTS)
    assert result.passed == 0 and time.time() - started < 15


def test_environment_is_scrubbed(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "super-secret")
    assert run_in_sandbox("pass", ['assert "HF_TOKEN" not in __import__("os").environ']).passed == 1
