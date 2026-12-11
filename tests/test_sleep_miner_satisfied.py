"""A mined task is a success only when the miner's "satisfied" value is JSON true.

``_mk_task`` read the field with ``bool(...)``, which is true for any non-empty
string. A reply with ``"satisfied": "false"`` or ``"no"`` was therefore recorded
as a success. Only the JSON boolean ``true`` now counts as satisfied.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from skillopt_sleep import llm_miner

DIGEST = SimpleNamespace(session_id="s1", project="/project", user_prompts=["x"], skills_used=[])


def _outcome(satisfied):
    obj = {
        "intent": "explain the unit conversion rule",
        "rubric": "Explains the rule.",
    }
    if satisfied is not None:
        obj["satisfied"] = satisfied
    return llm_miner._mk_task(DIGEST, obj, 0).outcome


@pytest.mark.parametrize("satisfied", [True, 1])
def test_only_json_true_counts_as_satisfied(satisfied):
    expected = "success" if satisfied is True else "fail"
    assert _outcome(satisfied) == expected


@pytest.mark.parametrize("satisfied", ["true", "false", "no", "yes", ""])
def test_string_values_are_not_satisfied(satisfied):
    assert _outcome(satisfied) == "fail"


@pytest.mark.parametrize("satisfied", [False, 0, None])
def test_false_like_values_are_not_satisfied(satisfied):
    assert _outcome(satisfied) == "fail"


def test_missing_field_is_not_satisfied():
    assert _outcome(None) == "fail"
