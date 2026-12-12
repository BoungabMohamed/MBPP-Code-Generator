"""Request/response models and input validation."""
from __future__ import annotations

import ast
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import MAX_DESCRIPTION_CHARS, MAX_TEST_CHARS, MAX_TESTS, MIN_DESCRIPTION_CHARS


def _require_single_assert(line: str) -> str:
    """Tests are executed in the sandbox, so only plain `assert ...` statements are accepted."""
    try:
        tree = ast.parse(line)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ValueError(f"Not valid Python: {line[:60]!r}") from None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise ValueError("Each test must be a single `assert ...` statement.")
    return line


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    example_tests: list[str] = Field(default_factory=list)
    run_tests: bool = False

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str) -> str:
        value = value.strip()
        if not MIN_DESCRIPTION_CHARS <= len(value) <= MAX_DESCRIPTION_CHARS:
            raise ValueError(f"The description must be between {MIN_DESCRIPTION_CHARS} and {MAX_DESCRIPTION_CHARS} characters.")
        return value

    @field_validator("example_tests")
    @classmethod
    def _check_tests(cls, values: list[str]) -> list[str]:
        tests = [v.strip() for v in values if v.strip()]
        if len(tests) > MAX_TESTS:
            raise ValueError(f"At most {MAX_TESTS} tests are allowed.")
        for test in tests:
            if len(test) > MAX_TEST_CHARS:
                raise ValueError(f"Each test must be at most {MAX_TEST_CHARS} characters.")
            _require_single_assert(test)
        return tests

    @model_validator(mode="after")
    def _tests_needed_to_run(self) -> "GenerateRequest":
        if self.run_tests and not self.example_tests:
            raise ValueError("Add at least one assert line to run tests against the generated code.")
        return self


class GenerationInfo(BaseModel):
    new_tokens: int
    truncated: bool
    seconds: float
    device: str
    model: str


class ExecutionReport(BaseModel):
    passed: int
    total: int
    status: str  # ok | no_code | load_error | timeout | crash
    detail: str = ""


class GenerateResponse(BaseModel):
    code: str
    found_code_block: bool
    raw_output: str
    generation: GenerationInfo
    tests: Optional[ExecutionReport] = None


class Limits(BaseModel):
    min_description_chars: int
    max_description_chars: int
    max_tests: int
    max_test_chars: int


class HealthResponse(BaseModel):
    status: str  # ok | degraded
    model_loaded: bool
    model: Optional[str] = None
    device: Optional[str] = None
    code_execution: bool
    message: Optional[str] = None
    limits: Limits
