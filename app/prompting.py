"""Prompt construction and answer parsing.

These mirror, character for character, what the model saw during Part A (notebook §1 `build_messages`
and §2 `extract_code`), because a fine-tuned model should be queried the way it was trained.
"""
from __future__ import annotations

import re
from typing import Optional

SYSTEM_PROMPT = "You are an expert Python programmer. You write correct, concise, self-contained code."

_CODE_FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def build_messages(description: str, example_test: Optional[str] = None) -> list[dict[str, str]]:
    """Chat messages for one task. Training prompts always contained exactly one example test."""
    parts = [description.strip()]
    if example_test:
        parts.append(f"Your function must satisfy this example test:\n{example_test.strip()}")
    parts.append(
        "Reply with ONE self-contained Python code block (```python ... ```) that contains the function "
        "and any imports it needs. No explanations, no example usage, no test code."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def has_code_block(completion: str) -> bool:
    return _CODE_FENCE.search(completion) is not None


def extract_code(completion: str) -> str:
    """First fenced code block of an answer (an unterminated block is accepted); whole answer if no fence."""
    match = _CODE_FENCE.search(completion)
    return (match.group(1) if match else completion).strip()
