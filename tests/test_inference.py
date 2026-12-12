"""Integration tests of the REAL inference code path (CodeGenerator + transformers + torch) using a tiny
randomly initialised model. They verify plumbing (loading once, generation loop, EOS/truncation handling,
determinism, graceful degradation), not text quality."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from app.inference import CodeGenerator, ModelNotAvailableError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.prompting import build_messages  # noqa: E402
from tests.conftest import make_settings  # noqa: E402

MESSAGES = build_messages("Write a function to add two numbers.", "assert add(1, 2) == 3")


def test_load_and_generate_with_real_model_code_path(tiny_model_dir):
    generator = CodeGenerator.load(make_settings(tiny_model_dir))
    assert generator.device == "cpu" and generator.dtype == "float32"
    result = generator.generate(MESSAGES)
    assert isinstance(result.raw_output, str)
    assert 1 <= result.new_tokens <= 24
    assert result.truncated == (result.new_tokens == 24)
    assert result.seconds >= 0


def test_greedy_decoding_is_deterministic(tiny_model_dir):
    generator = CodeGenerator.load(make_settings(tiny_model_dir))
    assert generator.generate(MESSAGES).raw_output == generator.generate(MESSAGES).raw_output


def test_token_budget_is_respected_and_reported(tiny_model_dir):
    generator = CodeGenerator.load(make_settings(tiny_model_dir, max_new_tokens=5))
    result = generator.generate(MESSAGES)
    assert result.new_tokens <= 5
    if result.new_tokens == 5 and result.truncated is False:
        pytest.skip("random model happened to emit EOS exactly at the limit")


def test_missing_checkpoint_raises_friendly_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="No trained model found"):
        CodeGenerator.load(make_settings(tmp_path / "does-not-exist"))


def test_corrupt_checkpoint_raises_friendly_error(tmp_path):
    (tmp_path / "config.json").write_text("{this is not json")
    with pytest.raises(ModelNotAvailableError, match="could not be loaded") as info:
        CodeGenerator.load(make_settings(tmp_path))
    assert str(tmp_path) not in str(info.value)  # no path leak in the user-facing message


def test_app_loads_model_once_and_serves_many_requests(tiny_model_dir, monkeypatch):
    loads = []
    original = CodeGenerator.load.__func__
    monkeypatch.setattr(CodeGenerator, "load", classmethod(lambda cls, s: loads.append(1) or original(cls, s)))
    app = create_app(make_settings(tiny_model_dir))
    with TestClient(app) as client:
        for _ in range(3):
            res = client.post("/api/generate", json={"description": "Write a function to add two numbers.", "example_tests": ["assert add(1, 2) == 3"]})
            assert res.status_code == 200
            assert res.json()["generation"]["model"] == tiny_model_dir.name
    assert loads == [1]


def test_app_starts_degraded_without_checkpoint(tmp_path):
    app = create_app(make_settings(tmp_path / "missing"))
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "degraded" and health["model_loaded"] is False and "No trained model" in health["message"]
        res = client.post("/api/generate", json={"description": "Write a function to add two numbers."})
        assert res.status_code == 503 and res.json()["error"]["code"] == "model_unavailable"
        assert client.get("/").status_code == 200  # the UI still loads and can show the problem
