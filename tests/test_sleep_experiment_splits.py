"""gbrain/transfer experiments must score on a real test split and never
let test outcomes change how many training nights run."""
import pytest

from skillopt_sleep.backend import Backend
from skillopt_sleep.experiments import run_gbrain, run_transfer
from skillopt_sleep.memory import set_learned
from skillopt_sleep.types import EditRecord, TaskRecord


class Scripted(Backend):
    def __init__(self, reverse):
        self.reverse = reverse

    def attempt(self, task, skill, memory, sample_id=0):
        edited = "Use uppercase." in skill
        ok = edited != (task.split == "test" and self.reverse)
        return "success" if ok else "failure"

    def reflect(self, *args, **kwargs):
        return [EditRecord("skill", "add", "Use uppercase.", rationale="fixture")]


SKILL = set_learned("# Test", [])
JUDGE = {"kind": "rule", "checks": [{"op": "contains", "arg": "success"}]}


def _tasks(splits=("train", "val", "test")):
    return [TaskRecord(id=s, intent=s, project="p", split=s,
                       reference_kind="rule", judge=JUDGE) for s in splits]


def test_transfer_requires_test_split():
    with pytest.raises(ValueError, match="test"):
        run_transfer.run_seed(
            "fixture", SKILL, _tasks(("train", "val")),
            source=Scripted(True), target=Scripted(True), nights=1,
            edit_budget=1, limit_replay=0, limit_holdout=0, do_direct=False)


def test_gbrain_requires_every_split():
    for splits in (("train", "test"), ("val", "test"), ("train", "val")):
        with pytest.raises(ValueError):
            run_gbrain.run_seed(Scripted(False), "fixture", SKILL, _tasks(splits),
                                nights=1, slow_update=False)


def test_gbrain_nights_independent_of_test_scores():
    runs = [run_gbrain.run_seed(Scripted(rev), "fixture", SKILL, _tasks(),
                                nights=3, slow_update=False)["nights"]
            for rev in (False, True)]
    assert runs == [3, 3]
