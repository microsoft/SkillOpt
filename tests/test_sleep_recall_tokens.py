from __future__ import annotations

from skillopt_sleep.cjk import tokenize
from skillopt_sleep.dream import recall_similar
from skillopt_sleep.types import TaskRecord


def _task(task_id: str, intent: str) -> TaskRecord:
    return TaskRecord(
        id=task_id,
        project="/p",
        intent=intent,
        reference_kind="rubric",
        reference="r",
        split="train",
    )


def test_issue_560_traditional_chinese_recall() -> None:
    new = [_task("n1", "解釋單位換算規則")]
    history = [_task("h1", "解釋單位換算規則的方法")]
    result = recall_similar(new, history, 5)
    assert [(t.id, t.derived_from) for t in result] == [("recall:h1", "h1")]


def test_issue_560_simplified_chinese_recall() -> None:
    new = [_task("n1", "解释单位换算规则")]
    history = [_task("h1", "解释单位换算规则的方法")]
    result = recall_similar(new, history, 5)
    assert [(t.id, t.derived_from) for t in result] == [("recall:h1", "h1")]


def test_unrelated_chinese_task_not_recalled() -> None:
    new = [_task("n1", "整理每日新聞摘要")]
    history = [_task("h1", "修復登入錯誤")]
    assert recall_similar(new, history, 5) == []


def test_shared_function_word_does_not_recall_unrelated_chinese_task() -> None:
    new = [_task("n1", "整理每日的新聞")]
    history = [_task("h1", "修復登入的錯誤")]
    assert recall_similar(new, history, 5) == []


def test_non_ascii_word_kept_as_a_whole() -> None:
    assert "règle" in tokenize("la règle")


def test_english_word_rules_match_legacy() -> None:
    tokens = tokenize("the rule")
    assert "rule" in tokens
    assert "the" in tokens


def test_pure_english_matches_legacy_tokens() -> None:
    import re

    for text in ("Fix the login bug in API v2", "explain unit conversion rules"):
        legacy = {
            w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2
        }
        assert tokenize(text) == legacy
