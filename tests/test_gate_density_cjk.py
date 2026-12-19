"""Semantic density counts CJK characters, so a Chinese skill is not inflated.

``compute_semantic_density`` counted only ASCII words in the denominator. A
skill written mostly in Chinese had few ASCII words, so one English keyword
such as ``MUST`` made its density about five times that of an equivalent
English skill. Each CJK, kana or hangul character now counts as one word.
English skills are scored as before.
"""

from __future__ import annotations

import pytest

from skillopt.evaluation.gate import compute_semantic_density

CHINESE_SKILL = (
    "请仔细阅读表格中的每一个单元格，并且在回答前核对单位与日期。" * 20 + "\nMUST check units before answering."
)
ENGLISH_SKILL = "Check units before answering. " * 5 + "MUST check units before answering."


def test_chinese_skill_with_one_keyword_is_not_inflated():
    assert compute_semantic_density(CHINESE_SKILL) < 0.05


def test_english_density_is_unchanged():
    assert compute_semantic_density(ENGLISH_SKILL) == pytest.approx(0.04)


def test_chinese_skill_without_keywords_has_zero_density():
    assert compute_semantic_density("请仔细阅读表格中的每一个单元格。") == 0.0


def test_empty_skill_has_zero_density():
    assert compute_semantic_density("") == 0.0
