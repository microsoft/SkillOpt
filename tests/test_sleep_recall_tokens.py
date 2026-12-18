"""Associative recall matches intents written in languages other than English.

``_tokens`` kept only ASCII letters and digits. An intent in Chinese produced no
tokens, so it was never recalled, and an accented word such as "règle" was
cut to "gle", which weakened every match on it. Non-ASCII tokens are now kept.
"""

from __future__ import annotations

import pytest

from skillopt_sleep.dream import _tokens, recall_similar
from skillopt_sleep.types import TaskRecord


def _task(task_id, intent, split="train"):
    return TaskRecord(
        id=task_id,
        project="/project",
        intent=intent,
        reference_kind="rubric",
        reference="r",
        split=split,
    )


def test_chinese_intent_produces_tokens():
    assert _tokens("解释单位换算规则")


def test_accented_word_is_kept_whole():
    assert "règle" in _tokens("explique la règle de conversion")


def test_chinese_task_is_recalled_from_history():
    history = [_task("h1", "解释单位换算规则的方法")]

    recalled = recall_similar([_task("n1", "解释单位换算规则")], history, 5)

    assert [t.id for t in recalled] == ["recall:h1"]


def test_french_task_is_recalled_from_history():
    history = [_task("h1", "expliquer la règle de conversion")]

    recalled = recall_similar([_task("n1", "explique la règle de conversion")], history, 5)

    assert [t.id for t in recalled] == ["recall:h1"]


def test_unrelated_chinese_task_is_not_recalled():
    history = [_task("h1", "写一首关于春天的诗")]

    assert recall_similar([_task("n1", "解释单位换算规则")], history, 5) == []


def test_english_matching_is_unchanged():
    history = [_task("h1", "check the units of 2024 data")]

    recalled = recall_similar([_task("n1", "check units in the 2024 data")], history, 5)

    assert [t.id for t in recalled] == ["recall:h1"]


@pytest.mark.parametrize("word", ["to", "of", "is"])
def test_short_ascii_words_are_still_ignored(word):
    assert word not in _tokens(f"{word} units")
