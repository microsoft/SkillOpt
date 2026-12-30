"""OfficeQA scoring keeps the sign and the scale of an amount.

Financial tables write a negative amount in brackets: (1,234) means -1,234.
Before the fix the brackets were dropped as punctuation, so (1,234) matched
1,234 and missed -1,234. "million" and "billion" were dropped as well, so
$5.2 billion matched $5.2 million. In a list each amount has its own scale, so
one scale that agrees must not hide another that does not.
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
        ("(1,234,567.5)", "-1,234,567.5"),
        ("(1234)", "-1,234"),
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
    ("malformed", "digits"),
    [
        ("(1,2)", "12"),
        ("(1,,234)", "1234"),
        ("(5,)", "5"),
        ("(12,34)", "1234"),
    ],
)
def test_malformed_thousands_are_not_a_negative_amount(malformed, digits):
    # The brackets and commas are dropped as punctuation, as before.
    assert evaluate(malformed, f"-{digits}")["em"] == 0.0
    assert evaluate(malformed, digits)["em"] == 1.0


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


@pytest.mark.parametrize(
    ("prediction", "gold", "f1"),
    [
        # Three of the four words agree: 1, 2 and one million.
        ("[1 million, 2 billion]", "[1 million, 2 million]", 0.75),
        # Without a space "million,2" is read as one word, so two of three agree.
        ("[1 million,2 billion]", "[1 million,2 million]", 2 / 3),
        ("[1 millions, 2 billions]", "[1 million, 2 million]", 0.75),
        ("$1 million and $2 billion", "$1 million and $2 million", 0.8),
        # Only the digits agree.
        ("[1 billion, 2 billion]", "[1 million, 2 million]", 0.5),
        # Swapped scales: the same words in another order, and F1 ignores order.
        ("[1 billion, 2 million]", "[1 million, 2 billion]", 1.0),
        ("[5 million, 5 billion]", "[5 billion, 5 million]", 1.0),
        # Partly labelled: only the second amount has a scale on both sides.
        ("[1, 2 billion, 3 million]", "[1 million, 2 million, 3]", 0.8),
        ("[1 million, 2 billion, 3]", "[1, 2 million, 3 billion]", 1.0),
    ],
)
def test_one_shared_scale_does_not_hide_a_mismatch(prediction, gold, f1):
    for first, second in [(prediction, gold), (gold, prediction)]:
        result = evaluate(first, second)

        assert result["em"] == 0.0
        assert result["f1"] == pytest.approx(f1)


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        ("[1 million, 2 billion]", "[1 million, 2 billion]"),
        ("[1.0 millions, 2 billions]", "[1 million, 2.0 billion]"),
        # An amount without a scale matches the same digits with any scale.
        ("[1 million, 2 billion]", "[1, 2]"),
        ("[1 million, 2 billion]", "[1, 2 billion]"),
        ("[1 million, 2, 3 billion]", "[1, 2 billion, 3 billion]"),
        ("[1, 2] million", "[1 million, 2 million]"),
        # A word that only contains a scale is not a scale.
        ("1 millionaire, 2 billion", "1 millionaire, 2"),
    ],
)
def test_list_without_a_scale_conflict_still_matches(prediction, gold):
    for first, second in [(prediction, gold), (gold, prediction)]:
        result = evaluate(first, second)

        assert result["em"] == 1.0
        assert result["f1"] == 1.0


@pytest.mark.parametrize(
    ("prediction", "gold", "f1"),
    [
        # The same amounts in another order: no exact match, full word overlap.
        ("[2 billion, 1 million]", "[1 million, 2 billion]", 1.0),
        ("[2, 1 billion]", "[1 billion, 2 million]", 1.0),
        # Another order and a wrong scale.
        ("[2 billion, 1 million]", "[1 million, 2 million]", 0.75),
        # Another number of amounts: two of three and two of two agree.
        ("[1 million, 2 billion, 3 million]", "[1 million, 2 million]", 0.8),
        # No scale in common: the digits agree and the scales do not.
        ("[1 million, 2]", "[1, 2 billion]", 2 / 3),
        # A shared scale earns nothing when every amount is wrong.
        ("[1 million, 2 billion]", "[5 million, 6 million]", 0.0),
    ],
)
def test_lists_that_differ_in_order_amounts_or_every_scale(prediction, gold, f1):
    for first, second in [(prediction, gold), (gold, prediction)]:
        result = evaluate(first, second)

        assert result["em"] == 0.0
        assert result["f1"] == pytest.approx(f1)
