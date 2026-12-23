"""Items with more than seven choices must load and shuffle without an IndexError."""

from types import SimpleNamespace

import pytest

from skillopt.envs.livemathematicianbench.dataloader import (
    LiveMathematicianBenchDataLoader,
    _coerce_choices,
)


@pytest.mark.parametrize("count", [8, 9, 10])
def test_plain_string_choices_beyond_seven_load(count):
    raw = [f"option {i}" for i in range(count)]

    choices = _coerce_choices(raw)

    assert [c["label"] for c in choices] == [chr(ord("A") + i) for i in range(count)]
    assert [c["text"] for c in choices] == raw


def test_dict_choices_beyond_seven_without_labels_load():
    raw = [{"text": f"option {i}"} for i in range(8)]

    choices = _coerce_choices(raw)

    assert len(choices) == 8
    assert choices[7]["label"] == "H"


def test_shuffle_keeps_the_gold_answer_for_nine_choices():
    raw = [f"option {i}" for i in range(9)]
    choices = _coerce_choices(raw)
    item = {
        "id": "item-9",
        "choices": choices,
        "correct_choice": {"label": "I", "text": "option 8"},
    }
    stub = SimpleNamespace(
        shuffle_choices=True,
        _item_shuffle_seed=LiveMathematicianBenchDataLoader._item_shuffle_seed,
    )

    shuffled = LiveMathematicianBenchDataLoader._shuffle_item_choices(stub, item, seed=3)

    gold_label = shuffled["correct_choice"]["label"]
    matches = [c for c in shuffled["choices"] if c["label"] == gold_label]
    assert len(matches) == 1
    assert matches[0]["text"] == "option 8"
    assert len(shuffled["choices"]) == 9
