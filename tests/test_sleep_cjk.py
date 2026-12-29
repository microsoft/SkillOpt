from __future__ import annotations

import pytest

from skillopt_sleep import cjk, harvest
from skillopt_sleep.cjk import has_cjk, is_cjk_char, normalize, tokenize
from skillopt_sleep.dream import _tokens
from skillopt_sleep.harvest import _detect_feedback
from skillopt_sleep.mine import _legacy_target_tokens, _target_tokens, filter_tasks_for_target
from skillopt_sleep.types import TaskRecord


def test_normalize_nfkc_casefold() -> None:
    assert normalize("Ｒｕｌｅ") == "rule"
    assert normalize("Règle") == "règle"


def test_is_cjk_char_ranges() -> None:
    for ch in ("中", "㐀", "あ", "ア", "한", "豈", "ｶ"):
        assert is_cjk_char(ch)
    for ch in ("a", "1", "，", " "):
        assert not is_cjk_char(ch)


def test_has_cjk() -> None:
    assert has_cjk("中文 task")
    assert not has_cjk("plain English")


def test_ascii_text_never_reaches_the_per_character_check(monkeypatch) -> None:
    def fail(_ch: str) -> bool:
        raise AssertionError("ASCII text must take the fast path")

    monkeypatch.setattr(cjk, "is_cjk_char", fail)
    text = "Fix the login bug in API v2, thanks"
    assert not has_cjk(text)
    assert _tokens(text) == {"fix", "the", "login", "bug", "api", "thanks"}
    assert _target_tokens(text) == _legacy_target_tokens(text)
    assert _detect_feedback(text) == ["pos:thanks"]


def test_tokenize_cjk_bigrams_only() -> None:
    assert tokenize("單位換算") == {"單位", "位換", "換算"}


def test_tokenize_drops_single_cjk_characters() -> None:
    assert tokenize("React 的 bug") == {"react", "bug"}


def test_tokenize_mixed_text() -> None:
    assert tokenize("解釋 unit rules") == {"解釋", "unit", "rules"}


def test_target_tokens_english_matches_original() -> None:
    assert _target_tokens("Deploy service config to production") == [
        "deploy", "deploy",
        "service", "service",
        "config", "config",
        "production", "production",
    ]


def test_target_tokens_english_stopwords_unchanged() -> None:
    assert _target_tokens("Please update the project rule files") == [
        "please", "please",
    ]


def test_target_tokens_chinese_contains_bigrams() -> None:
    tokens = _target_tokens("解釋單位換算規則")
    assert {"單位", "換算", "規則"} <= set(tokens)
    assert all(len(token) == 2 for token in tokens)


def test_target_tokens_without_cjk_keeps_rare_word_characters() -> None:
    # U+3033 and U+303B are word characters in the CJK punctuation block.
    for text in ("foo\u3033bar", "foo\u303bbar"):
        assert not has_cjk(text)
        assert _target_tokens(text) == _legacy_target_tokens(text)


def test_chinese_function_words_do_not_pass_the_target_filter() -> None:
    def task(task_id: str, intent: str) -> TaskRecord:
        return TaskRecord(id=task_id, project="/p", intent=intent)

    related = task("related", "解釋單位換算")
    unrelated = task("unrelated", "這是我的貓,你看了嗎")
    skill = "# 單位換算\n\n這個技能的用途是處理單位換算,完成了的結果是表格。"
    assert filter_tasks_for_target([unrelated, related], skill) == [related]


def test_target_tokens_halfwidth_katakana_normalized() -> None:
    assert "カナ" in _target_tokens("ｶﾅ")


@pytest.mark.parametrize("text", [
    "這樣不對啦", "可以了，謝謝", "这样写对不对？", "如果不行的话就换一个库",
    "帮我修复失败的测试", "添加点赞功能", "不是很好", "这个结论并非正确",
])
def test_no_built_in_chinese_feedback_phrases(text: str) -> None:
    assert _detect_feedback(text) == []


def test_user_supplied_cjk_negative_phrase_matches_inside_a_sentence(monkeypatch) -> None:
    monkeypatch.setattr(harvest, "_NEGATIVE_FEEDBACK", harvest._NEGATIVE_FEEDBACK + ("還是壞的",))
    assert _detect_feedback("登入頁還是壞的，請再看一次") == ["neg:還是壞的"]


def test_user_supplied_cjk_positive_phrase(monkeypatch) -> None:
    monkeypatch.setattr(harvest, "_POSITIVE_FEEDBACK", harvest._POSITIVE_FEEDBACK + ("可以了",))
    assert _detect_feedback("這樣可以了，繼續") == ["pos:可以了"]
    assert _detect_feedback("還是不可以了") == []


def test_detect_feedback_english_unchanged() -> None:
    assert "neg:still broken" in _detect_feedback("it is still broken")
    assert "pos:perfect" in _detect_feedback("perfect, thanks")
    assert "pos:correct" not in _detect_feedback("this is not correct")
