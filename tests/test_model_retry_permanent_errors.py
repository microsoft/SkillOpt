"""A permanent HTTP error is raised after one call, and a transient one is retried.

The OpenAI-compatible and Qwen backends retried every exception with backoff,
so an HTTP 400 "invalid request" was sent five times with 31 seconds of sleep.
``is_retryable_error`` now classifies the status: 408, 429 and 5xx are retried,
other 4xx are raised at once, and an error without a status is retried.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from skillopt.model import openai_compatible_backend as ocb
from skillopt.model import qwen_backend as qb
from skillopt.model.common import HTTPStatusError, is_retryable_error


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_client_errors_are_permanent(status):
    assert is_retryable_error(StatusError(status)) is False


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_timeouts_rate_limits_and_server_errors_are_retryable(status):
    assert is_retryable_error(StatusError(status)) is True


def test_an_error_without_a_status_is_retryable():
    assert is_retryable_error(ConnectionError("connection reset")) is True
    assert is_retryable_error(RuntimeError("returned no choices")) is True


def test_a_boolean_status_is_not_treated_as_a_code():
    assert is_retryable_error(StatusError(True)) is True


@pytest.fixture
def sleeps(monkeypatch):
    recorded: list[float] = []
    monkeypatch.setattr(ocb.time, "sleep", lambda seconds: recorded.append(seconds))
    monkeypatch.setattr(qb.time, "sleep", lambda seconds: recorded.append(seconds))
    return recorded


def _openai_client(errors, calls):
    def create(**kwargs):
        calls.append(kwargs)
        if errors:
            raise errors.pop(0)
        message = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_openai_compatible_permanent_error_is_raised_after_one_call(monkeypatch, sleeps):
    calls: list[dict] = []
    client = _openai_client([StatusError(400)], calls)
    monkeypatch.setattr(ocb, "_get_client", lambda role: client)

    with pytest.raises(StatusError):
        ocb.chat_target_messages(
            messages=[{"role": "user", "content": "hi"}], max_completion_tokens=10, retries=5, stage="rollout"
        )

    assert len(calls) == 1
    assert sleeps == []


def test_openai_compatible_transient_error_is_retried(monkeypatch, sleeps):
    calls: list[dict] = []
    client = _openai_client([StatusError(503)], calls)
    monkeypatch.setattr(ocb, "_get_client", lambda role: client)

    text, _ = ocb.chat_target_messages(
        messages=[{"role": "user", "content": "hi"}], max_completion_tokens=10, retries=5, stage="rollout"
    )

    assert text == "ok"
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_qwen_permanent_error_is_raised_after_one_call(monkeypatch, sleeps):
    calls: list[int] = []

    def rejected(payload, timeout, config):
        calls.append(1)
        raise HTTPStatusError("Qwen chat API returned HTTP 400: invalid request", 400)

    monkeypatch.setattr(qb, "_post_chat_completion", rejected)

    with pytest.raises(HTTPStatusError):
        qb.chat_optimizer(system="s", user="u", retries=5, stage="optimizer")

    assert len(calls) == 1
    assert sleeps == []


def test_qwen_transient_error_is_retried_until_the_limit(monkeypatch, sleeps):
    calls: list[int] = []

    def overloaded(payload, timeout, config):
        calls.append(1)
        raise HTTPStatusError("Qwen chat API returned HTTP 503: busy", 503)

    monkeypatch.setattr(qb, "_post_chat_completion", overloaded)

    with pytest.raises(RuntimeError, match="failed after 5 retries"):
        qb.chat_optimizer(system="s", user="u", retries=5, stage="optimizer")

    assert len(calls) == 5
