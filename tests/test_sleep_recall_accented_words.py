"""Accented words must stay whole in the non-CJK token path of associative recall."""

from skillopt_sleep.dream import _tokens


def test_accented_word_is_kept_whole():
    assert "règle" in _tokens("Suivez la règle de sécurité")


def test_accented_word_is_not_split_into_a_fragment():
    tokens = _tokens("règle")
    assert "gle" not in tokens
    assert tokens == {"règle"}


def test_ascii_tokens_are_unchanged():
    assert _tokens("Use pytest for tests, not 42 or ab") == {"use", "pytest", "for", "not", "tests"}


def test_cjk_text_still_uses_the_cjk_tokenizer():
    assert _tokens("解释单位换算规则")
