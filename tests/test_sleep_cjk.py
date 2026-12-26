from __future__ import annotations

from skillopt_sleep.cjk import has_cjk, is_cjk_char, normalize, tokenize
from skillopt_sleep.harvest import _detect_feedback
from skillopt_sleep.mine import _target_tokens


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


def test_tokenize_cjk_chars_and_bigrams() -> None:
    tokens = tokenize("單位換算")
    assert {"單", "位", "換", "算"} <= tokens
    assert {"單位", "位換", "換算"} <= tokens
    assert "位換" in tokens


def test_tokenize_mixed_text() -> None:
    tokens = tokenize("解釋 unit rules")
    assert "解" in tokens and "解釋" in tokens
    assert "unit" in tokens and "rules" in tokens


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
    assert "單" in tokens
    assert "單位" in tokens
    assert "換算" in tokens
    assert "規則" in tokens


def test_target_tokens_halfwidth_katakana_normalized() -> None:
    assert "カナ" in _target_tokens("ｶﾅ")


def test_detect_feedback_chinese_negative() -> None:
    assert "neg:不對" in _detect_feedback("這樣不對啦")


def test_detect_feedback_chinese_positive() -> None:
    sig = _detect_feedback("可以了，謝謝")
    assert "pos:可以了" in sig
    assert "pos:謝謝" in sig


def test_detect_feedback_chinese_negated_positive() -> None:
    assert "pos:可以了" not in _detect_feedback("還是不可以了")


def test_detect_feedback_english_unchanged() -> None:
    assert "neg:still broken" in _detect_feedback("it is still broken")
    assert "pos:perfect" in _detect_feedback("perfect, thanks")
    assert "pos:correct" not in _detect_feedback("this is not correct")
