"""Process-wide concurrency budget for target model requests."""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_LOCK = threading.Lock()
_SEMAPHORE: threading.BoundedSemaphore | None = None


def configure_request_budget(limit: int) -> None:
    """Set the maximum number of concurrent target requests; zero is unlimited."""
    global _SEMAPHORE
    limit = int(limit or 0)
    if limit < 0:
        raise ValueError("max_concurrent_requests must be non-negative")
    with _LOCK:
        _SEMAPHORE = threading.BoundedSemaphore(limit) if limit else None


@contextmanager
def target_request_slot() -> Iterator[None]:
    """Acquire one target-request slot when a process-wide budget is configured."""
    with _LOCK:
        semaphore = _SEMAPHORE
    if semaphore is None:
        yield
        return
    semaphore.acquire()
    try:
        yield
    finally:
        semaphore.release()
