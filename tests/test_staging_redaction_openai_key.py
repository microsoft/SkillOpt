"""The OpenAI ``sk-`` key pattern must not eat the tail of hyphenated words.

Regression for #522: ``ask-a-question`` was rewritten to
``a[REDACTED_OPENAI_KEY]`` in staged reports and harvested session text.
"""
from __future__ import annotations

import pytest

from skillopt_sleep import harvest_codex, harvest_copilot
from skillopt_sleep.staging import redact_secrets


@pytest.mark.parametrize(
    "text",
    [
        "and ask-a-question framing",
        "a task-specific rule",
        "a task-specific-guidance rule",
    ],
)
def test_hyphenated_prose_is_not_redacted(text: str) -> None:
    assert redact_secrets(text) == text
    assert harvest_codex._sanitize_text(text) == text
    assert harvest_copilot._sanitize_text(text) == text


@pytest.mark.parametrize(
    "secret",
    [
        "sk-abcdefghijklmnop",
        "sk-1234567890abcdef",
        "sk-proj-AbCdEf1234567890",
    ],
)
@pytest.mark.parametrize(
    "template",
    ["{}", "key {} here", "'{}'", "OPENAI={}", "x-{}"],
)
def test_openai_keys_next_to_other_text_still_redact(template: str, secret: str) -> None:
    out = redact_secrets(template.format(secret))
    assert secret not in out
    assert secret[3:] not in out


@pytest.mark.parametrize(
    "secret",
    ["sk-1234567890abcdef", "sk-proj-AbCdEf1234567890", "sk-ABCDEFGHIJKLMNOP"],
)
def test_openai_keys_glued_to_a_word_still_redact(secret: str) -> None:
    # A key glued to preceding letters (e.g. clipped mid-token) still has the
    # digits or upper-case letters that ordinary hyphenated words lack.
    out = redact_secrets("x" * 50 + secret)
    assert out == "x" * 50 + "[REDACTED_OPENAI_KEY]"
