from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from skillopt.model.request_budget import configure_request_budget, target_request_slot


def test_target_request_budget_limits_concurrent_requests():
    configure_request_budget(2)
    active = 0
    max_active = 0
    lock = threading.Lock()

    def run_one():
        nonlocal active, max_active
        with target_request_slot():
            with lock:
                active += 1
                max_active = max(max_active, active)
            threading.Event().wait(0.05)
            with lock:
                active -= 1

    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(lambda _: run_one(), range(6)))
    finally:
        configure_request_budget(0)

    assert max_active == 2


def test_zero_request_budget_is_unlimited():
    configure_request_budget(0)

    with target_request_slot():
        with target_request_slot():
            pass
