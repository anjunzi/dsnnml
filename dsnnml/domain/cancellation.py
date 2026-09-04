"""Thread-safe cooperative cancellation shared by control and execution layers."""

from __future__ import annotations

import threading
from typing import Any


class CancellationRequested(RuntimeError):
    """Raised when execution reaches a safe point after cancellation."""

    def __init__(self, reason: str = "", safe_point: str = ""):
        self.reason = reason
        self.safe_point = safe_point
        message = "cancellation requested"
        if safe_point:
            message += f" at {safe_point}"
        if reason:
            message += f": {reason}"
        super().__init__(message)


class CancellationToken:
    """One-way cancellation signal; the first request reason is retained."""

    def __init__(self, event: Any = None) -> None:
        self._event = event if event is not None else threading.Event()
        self._lock = threading.Lock()
        self._reason = ""

    @property
    def is_requested(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def request(self, reason: str = "") -> bool:
        with self._lock:
            first_request = not self._event.is_set()
            if first_request:
                self._reason = reason
                self._event.set()
            return first_request

    def raise_if_requested(self, safe_point: str = "") -> None:
        if self._event.is_set():
            raise CancellationRequested(self.reason, safe_point)
