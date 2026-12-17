"""OfficeQA answers written with a Unicode minus sign match their ASCII form.

PDF text extraction often writes a negative number with U+2212 (the minus
sign, "−") instead of the hyphen-minus "-". The two look the same in a table,
but before the fix "−5.2" and "-5.2" normalized to different strings and
scored 0.
"""

import pytest

from skillopt.envs.officeqa.evaluator import evaluate, normalize_answer


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("−5.2", "-5.2"),
        ("-5.2", "−5.2"),
        ("−1,234.5 million", "-1234.5"),
        ("−12.5%", "-12.5%"),
        ("−0.75", "-0.75"),
    ],
)
def test_unicode_minus_matches_hyphen_minus(prediction, gold):
    result = evaluate(prediction, gold)

    assert result["em"] == 1.0
    assert result["f1"] == 1.0


def test_unicode_minus_is_normalized_to_hyphen_minus():
    assert normalize_answer("−5.2") == normalize_answer("-5.2") == "-5.2"


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("−5.2", "5.2"),
        ("5.2", "−5.2"),
        ("−5", "-6"),
    ],
)
def test_the_sign_still_matters_when_it_differs(prediction, gold):
    assert evaluate(prediction, gold)["em"] == 0.0
