"""API tests. The model is replaced by a test double here: these tests cover request validation, wiring and
error handling, not model quality (see test_inference.py and scripts/smoke_test.py for the real code path)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.inference import PromptTooLongError
from app.main import create_app
from tests.conftest import FakeGenerator, make_settings

VALID = {"description": "Write a function to add two numbers.", "example_tests": ["assert add(1, 2) == 3"]}


@pytest.fixture()
def fake() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture()
def client(fake, tmp_path):
    app = create_app(make_settings(tmp_path / "none"), generator=fake)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_health_ok(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["model"] == "fake"
    assert body["limits"]["max_description_chars"] == 1000


def test_generate_returns_structured_result(client, fake):
    res = client.post("/api/generate", json=VALID)
    assert res.status_code == 200
    body = res.json()
    assert body["code"] == "def add(a, b):\n    return a + b"
    assert body["found_code_block"] is True and body["tests"] is None
    assert body["generation"] == {"new_tokens": 12, "truncated": False, "seconds": 0.01, "device": "cpu", "model": "fake"}
    # the model got the training-format prompt including the example test
    user_prompt = fake.calls[0][1]["content"]
    assert "assert add(1, 2) == 3" in user_prompt and user_prompt.startswith("Write a function to add two numbers.")


def test_only_first_test_is_shown_to_model_but_all_are_run(client, fake):
    payload = {**VALID, "example_tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(1, 1) == 3"], "run_tests": True}
    body = client.post("/api/generate", json=payload).json()
    user_prompt = fake.calls[0][1]["content"]
    assert "add(1, 2)" in user_prompt and "add(0, 0)" not in user_prompt
    assert body["tests"]["total"] == 3 and body["tests"]["passed"] == 2 and body["tests"]["status"] == "ok"


def test_run_tests_all_pass(client):
    body = client.post("/api/generate", json={**VALID, "run_tests": True}).json()
    assert body["tests"] == {"passed": 1, "total": 1, "status": "ok", "detail": ""}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"description": ""},
        {"description": "short"},
        {"description": "x" * 1001},
        {"description": 123},
        {**VALID, "example_tests": ["print('hi')"]},
        {**VALID, "example_tests": ["import os"]},
        {**VALID, "example_tests": ["assert (", ]},
        {**VALID, "example_tests": ["assert True"] * 6},
        {**VALID, "example_tests": ["assert " + "1 == 1 and " * 40 + "True"]},
        {**VALID, "example_tests": [], "run_tests": True},
        {**VALID, "unexpected": "field"},
    ],
)
def test_invalid_input_is_rejected_without_calling_the_model(client, fake, payload):
    res = client.post("/api/generate", json=payload)
    assert res.status_code == 422
    error = res.json()["error"]
    assert error["code"] == "invalid_input" and error["message"]
    assert fake.calls == []


def test_malformed_json_is_rejected(client):
    res = client.post("/api/generate", content=b"{not json", headers={"Content-Type": "application/json"})
    assert res.status_code == 422 and res.json()["error"]["code"] == "invalid_input"


def test_validation_errors_do_not_echo_input(client):
    secret = "api_key_12345"
    res = client.post("/api/generate", json={**VALID, "example_tests": [f"print('{secret}')"]})
    assert res.status_code == 422 and secret not in res.text


def test_generation_failure_is_generic(tmp_path):
    fake = FakeGenerator(error=RuntimeError("CUDA OOM at /home/someone/secret/path"))
    with TestClient(create_app(make_settings(tmp_path / "x"), generator=fake), raise_server_exceptions=False) as client:
        res = client.post("/api/generate", json=VALID)
    assert res.status_code == 500 and res.json()["error"]["code"] == "generation_failed"
    assert "secret" not in res.text and "CUDA" not in res.text


def test_prompt_too_long_maps_to_422(tmp_path):
    fake = FakeGenerator(error=PromptTooLongError("The input is too long for the model (2000 tokens, limit 1024)."))
    with TestClient(create_app(make_settings(tmp_path / "x"), generator=fake)) as client:
        res = client.post("/api/generate", json=VALID)
    assert res.status_code == 422 and res.json()["error"]["code"] == "input_too_long"


def test_empty_model_answer_is_returned_not_crashed(tmp_path):
    fake = FakeGenerator(raw_output="")
    with TestClient(create_app(make_settings(tmp_path / "x"), generator=fake)) as client:
        body = client.post("/api/generate", json={**VALID, "run_tests": True}).json()
    assert body["code"] == "" and body["found_code_block"] is False and body["tests"]["status"] == "no_code"


def test_code_execution_can_be_disabled(tmp_path):
    settings = make_settings(tmp_path / "x", enable_code_execution=False)
    with TestClient(create_app(settings, generator=FakeGenerator())) as client:
        assert client.get("/api/health").json()["code_execution"] is False
        res = client.post("/api/generate", json={**VALID, "run_tests": True})
    assert res.status_code == 400 and res.json()["error"]["code"] == "code_execution_disabled"


def test_frontend_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "MBPP Code Generator" in page.text
    assert client.get("/app.js").status_code == 200 and client.get("/styles.css").status_code == 200


def test_unknown_api_route_is_404(client):
    assert client.get("/api/nope").status_code == 404


def test_shutdown_releases_the_model(fake, tmp_path):
    app = create_app(make_settings(tmp_path / "x"), generator=fake)
    with TestClient(app):
        assert fake.closed is False
    assert fake.closed is True and app.state.generator is None
