"""Inference service: loads the trained model once and turns chat messages into a generated answer.

Generation settings deliberately match the Part A evaluation: greedy decoding, repetition_penalty=1.0,
the same token budget and the same end-of-turn tokens, so the app reproduces what was measured.
"""
from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .config import MAX_PROMPT_TOKENS, Settings

logger = logging.getLogger(__name__)


class ModelNotAvailableError(RuntimeError):
    """The checkpoint is missing or cannot be loaded. The message is safe to show to users."""


class PromptTooLongError(ValueError):
    """The rendered prompt exceeds the supported length."""


@dataclass(frozen=True)
class GenerationResult:
    raw_output: str
    new_tokens: int
    truncated: bool  # True when the token budget ran out before the model finished its answer
    seconds: float


class TextGenerator(Protocol):
    """What the API needs from an inference backend (lets tests substitute a double for the real model)."""

    model_name: str
    device: str

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult: ...

    def close(self) -> None: ...


def _resolve_device(preference: str) -> torch.device:
    if preference == "cuda" and not torch.cuda.is_available():
        logger.warning("DEVICE=cuda requested but CUDA is unavailable; falling back to CPU")
        return torch.device("cpu")
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.float32  # fp16/bf16 matmuls are slow or unsupported on many CPUs


class CodeGenerator:
    """Holds the model and tokenizer; `generate` is thread-safe (calls are serialised)."""

    def __init__(self, model, tokenizer, *, device: torch.device, model_name: str, max_new_tokens: int) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self.device = device.type
        self.model_name = model_name
        self.dtype = str(model.dtype).removeprefix("torch.")

        eos_ids = {tokenizer.eos_token_id}
        extra = getattr(model.generation_config, "eos_token_id", None)
        if extra is not None:
            eos_ids.update([extra] if isinstance(extra, int) else extra)
        self._eos_ids = sorted(i for i in eos_ids if i is not None)
        self._eos_tensor = torch.tensor(self._eos_ids, device=device)
        self._gen_config = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.0,
            eos_token_id=self._eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )

    @classmethod
    def load(cls, settings: Settings) -> "CodeGenerator":
        """Load the trained model from `settings.model_dir`, or from the Hub when `model_repo_id` is set."""
        local = settings.model_dir.is_dir() and (settings.model_dir / "config.json").is_file()
        if local:
            source, name = str(settings.model_dir), settings.model_dir.name
        elif settings.model_repo_id:
            source, name = settings.model_repo_id, settings.model_repo_id
        else:
            raise ModelNotAvailableError(
                "No trained model found. Place the model files in the 'models/grpo-mbpp' folder "
                "(see README) or set MODEL_REPO_ID to your Hugging Face repository."
            )

        device = _resolve_device(settings.device)
        dtype = _pick_dtype(device)
        dtype_kwarg = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
        logger.info("Loading model '%s' on %s (%s)...", name, device.type, str(dtype).removeprefix("torch."))
        started = time.perf_counter()
        try:
            tokenizer = AutoTokenizer.from_pretrained(source)
            model = AutoModelForCausalLM.from_pretrained(source, **{dtype_kwarg: dtype}).to(device).eval()
        except Exception as exc:  # noqa: BLE001 - surfaced as one friendly error; details go to the log
            logger.exception("Could not load model from %s", source)
            raise ModelNotAvailableError(
                "The model files could not be loaded. Check that the checkpoint is complete and that "
                "MODEL_DIR / MODEL_REPO_ID point to it (see the server log for details)."
            ) from exc
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        logger.info("Model ready in %.1fs", time.perf_counter() - started)
        return cls(model, tokenizer, device=device, model_name=name, max_new_tokens=settings.max_new_tokens)

    def generate(self, messages: list[dict[str, str]]) -> GenerationResult:
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = self._tokenizer(text, return_tensors="pt", add_special_tokens=False)
        prompt_len = encoded["input_ids"].shape[1]
        if prompt_len > MAX_PROMPT_TOKENS:
            raise PromptTooLongError(f"The input is too long for the model ({prompt_len} tokens, limit {MAX_PROMPT_TOKENS}).")
        encoded = encoded.to(self._model.device)

        with self._lock:
            started = time.perf_counter()
            with torch.inference_mode():
                output = self._model.generate(**encoded, generation_config=self._gen_config)
            elapsed = time.perf_counter() - started

        generated = output[0, prompt_len:]
        is_eos = torch.isin(generated, self._eos_tensor)
        finished = bool(is_eos.any())
        new_tokens = int(is_eos.int().argmax().item()) + 1 if finished else int(generated.shape[0])
        return GenerationResult(
            raw_output=self._tokenizer.decode(generated, skip_special_tokens=True),
            new_tokens=new_tokens,
            truncated=not finished,
            seconds=round(elapsed, 2),
        )

    def close(self) -> None:
        """Release the model (called on application shutdown)."""
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

