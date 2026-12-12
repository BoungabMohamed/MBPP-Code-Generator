from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.inference import GenerationResult


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> Path:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tests.tiny_model import build_tiny_model

    return build_tiny_model(tmp_path_factory.mktemp("tiny-model"))


def make_settings(model_dir: Path, **overrides) -> Settings:
    base = dict(model_dir=model_dir, model_repo_id="", device="cpu", max_new_tokens=24, enable_code_execution=True)
    base.update(overrides)
    return Settings(**base)


class FakeGenerator:
    """TEST DOUBLE used only to test the API layer; the application itself never uses it."""

    model_name = "fake"
    device = "cpu"

    def __init__(self, raw_output: str = "```python\ndef add(a, b):\n    return a + b\n```", *, error: Exception | None = None):
        self.raw_output, self.error = raw_output, error
        self.calls: list[list[dict[str, str]]] = []
        self.closed = False

    def generate(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return GenerationResult(raw_output=self.raw_output, new_tokens=12, truncated=False, seconds=0.01)

    def close(self):
        self.closed = True
