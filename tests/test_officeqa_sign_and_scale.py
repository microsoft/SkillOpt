"""OfficeQA scoring keeps the sign and the scale of an amount.

Financial tables write a negative amount in brackets: (1,234) means -1,234.
Before the fix the brackets were dropped as punctuation, so (1,234) matched
1,234 and missed -1,234. "million" and "billion" were dropped as well, so
$5.2 billion matched $5.2 million.
"""

import pytest

from skillopt.envs.officeqa.evaluator import evaluate


@pytest.mark.parametrize(
    ("bracketed", "signed"),
    [
        ("(1,234)", "-1,234"),
        ("(1,234).", "-1234"),
        ("( 1,234.50 )", "-1234.5"),
        ("(.5)", "-0.5"),
        ("($1,234)", "-$1,234"),
        ("$(1,234)", "-1,234"),
        ("(12.5%)", "-12.5%"),
        ("(12.5)%", "-12.5%"),
        ("(1,234) million", "-1,234"),
        ("(1,234 million)", "-1,234 million"),
        ("(2,019)", "-2,019"),
        ("$(1950)", "-1950"),
        ("(1950) million", "-1950"),
    ],
)
def test_bracketed_amount_is_negative(bracketed, signed):
    unsigned = signed.replace("-", "")

    for prediction, gold in [(bracketed, signed), (signed, bracketed)]:
        result = evaluate(prediction, gold)
        assert result["em"] == 1.0
        assert result["f1"] == 1.0
    for prediction, gold in [(bracketed, unsigned), (unsigned, bracketed)]:
        result = evaluate(prediction, gold)
        assert result["em"] == 0.0
        assert result["f1"] == 0.0


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("(1,234)", "(1,234)"),
        # A bare year in brackets is a year.
        ("(2019)", "2019"),
        ("( 2019 ).", "2019"),
        # Zero has no sign.
        ("(0.0)", "0"),
        # The sign is already written.
        ("(-1,234)", "-1,234"),
        ("(\u22121,234)", "-1,234"),
        # Brackets around only part of the answer are punctuation, as before.
        ("1,234 (2019)", "1234 2019"),
        ("U.S. (Treasury)", "US Treasury"),
        ("(1) yes", "1 yes"),
        ("(1,234", "1234"),
        ("[2.81, 0.03]", "[2.81,0.030]"),
    ],
)
def test_other_brackets_keep_their_meaning(prediction, gold):
    result = evaluate(prediction, gold)

    assert result["em"] == 1.0
    assert result["f1"] == 1.0


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("$5.2 billion", "$5.2 million"),
        ("381 millions", "381 billion"),
        ("(5.2) billion", "-5.2 million"),
    ],
)
def test_million_does_not_match_billion(prediction, gold):
    result = evaluate(prediction, gold)

    assert result["em"] == 0.0
    # One of two tokens agrees: the digits match and the scale does not.
    assert result["f1"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("$2,602 million", "2,602"),
        ("2,602", "2,602 billion"),
        ("381 millions", "381 million"),
        ("$5.2 billion dollars", "5.2 billion"),
    ],
)
def test_scale_on_one_side_or_the_same_scale_still_matches(prediction, gold):
    result = evaluate(prediction, gold)

    assert result["em"] == 1.0
    assert result["f1"] == 1.0
