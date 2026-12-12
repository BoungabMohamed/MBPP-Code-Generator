"""Runtime configuration (environment variables) and fixed input limits."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input limits: enforced by the API and published to the UI through /api/health.
MIN_DESCRIPTION_CHARS = 10
MAX_DESCRIPTION_CHARS = 1000
MAX_TESTS = 5
MAX_TEST_CHARS = 300
MAX_PROMPT_TOKENS = 1024  # the model was trained with prompts of ~150-300 tokens

_VALID_DEVICES = {"auto", "cpu", "cuda"}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """Application settings. Everything is optional: the defaults work for a standard local run."""

    model_dir: Path            # local folder with the trained (merged) model
    model_repo_id: str         # optional Hugging Face repo id, used when `model_dir` does not exist
    device: str                # "auto" | "cpu" | "cuda"
    max_new_tokens: int        # same limit as in the Part A evaluation (256)
    enable_code_execution: bool

    @classmethod
    def from_env(cls) -> "Settings":
        model_dir = Path(os.getenv("MODEL_DIR", "models/grpo-mbpp")).expanduser()
        if not model_dir.is_absolute():
            model_dir = PROJECT_ROOT / model_dir
        device = os.getenv("DEVICE", "auto").strip().lower()
        if device not in _VALID_DEVICES:
            raise ValueError(f"DEVICE must be one of {sorted(_VALID_DEVICES)}, got {device!r}")
        return cls(
            model_dir=model_dir,
            model_repo_id=os.getenv("MODEL_REPO_ID", "").strip(),
            device=device,
            max_new_tokens=_env_int("MAX_NEW_TOKENS", 256, 16, 512),
            # The sandbox relies on POSIX resource limits and signals (Linux, macOS, WSL).
            enable_code_execution=_env_bool("ENABLE_CODE_EXECUTION", True) and os.name == "posix",
        )
