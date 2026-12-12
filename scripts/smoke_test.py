"""Real-inference smoke test: loads the configured trained checkpoint and answers a few small tasks.

Run it once after placing the model (see README). It uses exactly the application's code path
(Settings -> CodeGenerator.load -> prompt -> generate -> extract_code -> sandbox), so it verifies that the
predictions come from YOUR checkpoint on YOUR machine.

Exit codes: 0 = model loaded and answered every task, 1 = model could not be loaded, 2 = an empty answer.
(Passing the unit tests is reported but is not a pass/fail criterion of this script: it checks the pipeline.)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.inference import CodeGenerator, ModelNotAvailableError  # noqa: E402
from app.prompting import build_messages, extract_code  # noqa: E402
from app.sandbox import run_in_sandbox  # noqa: E402

# (description, tests) — the model sees only the first test, all of them are executed.
TASKS = [
    ("Write a function to find the largest number in a list.",
     ["assert largest_number([3, 9, 2]) == 9", "assert largest_number([-5, -1, -7]) == -1", "assert largest_number([4]) == 4"]),
    ("Write a python function to check whether the given number is even or not.",
     ["assert is_even(4) == True", "assert is_even(7) == False", "assert is_even(0) == True"]),
    ("Write a function to remove all spaces from a string.",
     ['assert remove_spaces("a b  c") == "abc"', 'assert remove_spaces("  ") == ""', 'assert remove_spaces("abc") == "abc"']),
    ("Write a python function to count the number of vowels in a string.",
     ['assert count_vowels("hello") == 2', 'assert count_vowels("xyz") == 0', 'assert count_vowels("education") == 5']),
]


def main() -> int:
    settings = Settings.from_env()
    print(f"Model dir: {settings.model_dir} | repo id: {settings.model_repo_id or '-'} | device: {settings.device}")
    try:
        generator = CodeGenerator.load(settings)
    except ModelNotAvailableError as exc:
        print(f"FAILED to load the model: {exc}")
        return 1
    print(f"Loaded '{generator.model_name}' on {generator.device} ({generator.dtype})\n")

    solved, empty = 0, 0
    for index, (description, tests) in enumerate(TASKS, start=1):
        result = generator.generate(build_messages(description, tests[0]))
        code = extract_code(result.raw_output)
        outcome = run_in_sandbox(code, tests) if settings.enable_code_execution else None
        empty += not code
        solved += bool(outcome and outcome.passed == outcome.total)
        verdict = f"{outcome.passed}/{outcome.total} tests ({outcome.status})" if outcome else "tests skipped (no sandbox on this OS)"
        print(f"── Task {index}: {description}\n   {result.new_tokens} tokens in {result.seconds}s | {verdict}")
        print("   " + (code.replace("\n", "\n   ") or "<empty answer>") + "\n")
    generator.close()

    if settings.enable_code_execution:
        print(f"Fully solved: {solved}/{len(TASKS)} tasks.")
    print("RESULT:", "pipeline OK" if not empty else f"{empty} empty answer(s)")
    return 2 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
