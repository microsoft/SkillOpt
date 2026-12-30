import pytest

from skillopt.envs.livemathematicianbench.evaluator import evaluate

CHOICES = [
    {"label": "A", "text": "2"},
    {"label": "B", "text": "3"},
    {"label": "C", "text": "5"},
]


@pytest.mark.parametrize(
    "response",
    [
        "<answer>B</answer>",
        "<answer>B.</answer>",
        "<answer>B)</answer>",
        "<answer>(B)</answer>",
        "<answer>[B]</answer>",
        "<answer>**B**</answer>",
        "<answer>(B) 3</answer>",
    ],
)
def test_wrapped_choice_label_is_scored_correct(response):
    result = evaluate(response, CHOICES[1], CHOICES)

    assert result["predicted_label"] == "B"
    assert result["em"] == 1.0


@pytest.mark.parametrize("response", ["<answer>(A)</answer>", "<answer>Option B</answer>", "<answer></answer>"])
def test_wrong_or_unparseable_label_is_not_scored_correct(response):
    assert evaluate(response, CHOICES[1], CHOICES)["em"] == 0.0


@pytest.mark.parametrize(
    "response",
    ["Use the <answer> tag format.\n<answer>B</answer>", "<answer>A, no wait<answer>B</answer>"],
)
def test_opening_tag_before_the_answer_is_not_part_of_it(response):
    result = evaluate(response, CHOICES[1], CHOICES)

    assert result["predicted_label"] == "B"
    assert result["em"] == 1.0


@pytest.mark.parametrize(
    "response",
    [
        "<answer>\\boxed{B}</answer>",
        "<answer>$\\boxed{B}$</answer>",
        "<answer>\\boxed{(B)}</answer>",
        "<answer>\\boxed{3}</answer>",
        "The sum is 3, so the answer is\n$\\boxed{B}$",
    ],
)
def test_boxed_choice_is_scored_as_the_choice_it_names(response):
    result = evaluate(response, CHOICES[1], CHOICES)

    assert result["predicted_label"] == "B"
    assert result["em"] == 1.0


def test_boxed_wrong_choice_is_not_scored_correct():
    result = evaluate("<answer>\\boxed{A}</answer>", CHOICES[1], CHOICES)

    assert result["predicted_label"] == "A"
    assert result["em"] == 0.0


GROUP_CHOICES = [
    {"label": "A", "text": "Every such group is simple."},
    {"label": "B", "text": "A finite group of order 4 is abelian."},
    {"label": "I", "text": "No such group exists."},
]


@pytest.mark.parametrize(
    ("response", "word"),
    [
        ("<answer>A finite group of order four is abelian</answer>", "A"),
        ("<answer>a finite group of order four is abelian</answer>", "A"),
        ("This is a contradiction.\nA contradiction, so the answer is B", "A"),
        ("I think the answer is B", "I"),
        ("<answer>a is prime</answer>", "A"),
        ("<answer>a - 1</answer>", "A"),
        ("<answer>a because it is even</answer>", "A"),
        ("<answer>i is imaginary</answer>", "I"),
        ("<answer>i - 1</answer>", "I"),
    ],
)
def test_leading_word_is_not_read_as_a_choice(response, word):
    correct = next(choice for choice in GROUP_CHOICES if choice["label"] == word)

    assert evaluate(response, correct, GROUP_CHOICES)["em"] == 0.0


@pytest.mark.parametrize("response", ["<answer>A or B</answer>", "<answer>(A) or (B)</answer>", "<answer>B and A</answer>", "<answer>B or A?</answer>", "<answer>A / B</answer>", "<answer>B / A</answer>", "<answer>B|A</answer>", "<answer>B | (A)</answer>"])
def test_answer_naming_two_choices_is_not_scored_correct(response):
    assert evaluate(response, GROUP_CHOICES[0], GROUP_CHOICES)["em"] == 0.0
    assert evaluate(response, GROUP_CHOICES[1], GROUP_CHOICES)["em"] == 0.0


@pytest.mark.parametrize(
    "response",
    [
        "<answer>(A) 2</answer>",
        "<answer>A. 2</answer>",
        "<answer>A: 2</answer>",
        "<answer>**A** 2</answer>",
        "<answer>A 2</answer>",
        "<answer>a 2</answer>",
        "<answer>a</answer>",
        "<answer>(a) 2</answer>",
        "<answer>A - 2</answer>",
        "<answer>A is correct</answer>",
    ],
)
def test_label_a_followed_by_text_is_scored_correct(response):
    assert evaluate(response, CHOICES[0], CHOICES)["em"] == 1.0


@pytest.mark.parametrize("response", ["<answer>B 3</answer>", "<answer>**B** 3</answer>", "<answer>B is correct</answer>", "<answer>B / 3</answer>"])
def test_unpunctuated_label_followed_by_text_is_scored_correct(response):
    assert evaluate(response, CHOICES[1], CHOICES)["em"] == 1.0


@pytest.mark.parametrize(
    "response",
    [
        "<answer>B or a similar choice</answer>",
        "<answer>B and a short proof</answer>",
        "<answer>(B) and a short proof</answer>",
    ],
)
def test_the_word_a_after_a_label_is_not_a_second_choice(response):
    assert evaluate(response, CHOICES[1], CHOICES)["em"] == 1.0
