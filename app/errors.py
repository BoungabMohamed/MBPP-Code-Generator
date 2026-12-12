"""Application errors that are safe to show to API clients."""
from __future__ import annotations


class AppError(Exception):
    """An error with an HTTP status, a stable machine-readable code and a user-facing message."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
