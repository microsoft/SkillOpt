"""A slow-update reply with only whitespace must count as unparsable and retry."""

import skillopt.optimizer.slow_update as slow_update


def _fake_chat(replies, calls):
    def chat(**kwargs):
        calls.append(kwargs)
        return replies[len(calls) - 1], {}

    return chat


def _run(monkeypatch, replies, parse_retries):
    calls = []
    monkeypatch.setattr(slow_update, "chat_optimizer", _fake_chat(replies, calls))
    result = slow_update.run_slow_update(
        "# Skill\n",
        [],
        [],
        [],
        parse_retries=parse_retries,
    )
    return result, calls


def test_whitespace_only_content_triggers_a_retry(monkeypatch):
    replies = ['{"slow_update_content": "   "}', '{"slow_update_content": "Check units."}']

    result, calls = _run(monkeypatch, replies, parse_retries=1)

    assert len(calls) == 2
    assert result["slow_update_content"] == "Check units."


def test_whitespace_only_content_without_retries_returns_none(monkeypatch):
    result, calls = _run(monkeypatch, ['{"slow_update_content": "  \\n "}'], parse_retries=0)

    assert len(calls) == 1
    assert result is None


def test_normal_content_is_returned_stripped(monkeypatch):
    result, calls = _run(
        monkeypatch,
        ['{"reasoning": "why", "slow_update_content": "  Rule A  "}'],
        parse_retries=0,
    )

    assert len(calls) == 1
    assert result == {"reasoning": "why", "slow_update_content": "Rule A"}
