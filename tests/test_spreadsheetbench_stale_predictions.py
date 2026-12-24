"""A SpreadsheetBench rollout must score this run's output, not an earlier run's.

The eval loop takes an existing ``<no>_pred.xlsx`` as the output of this run. A
run that was interrupted (Ctrl-C, OOM, a crash) before results.jsonl was written
leaves that file behind, and re-running into the same out dir scored it instead
of the new code's output. A ReAct run also re-applied the earlier ``solution.py``
to the other test cases.
"""

from __future__ import annotations

import json
import os
import shutil

import openpyxl
import pytest

from skillopt.envs.spreadsheetbench import codegen_agent, rollout

TASK = "T1"
ITEM = {
    "id": TASK,
    "instruction": "Put A1+A2 in B1.",
    "instruction_type": "Cell-Level Manipulation",
    "answer_position": "Sheet1!B1",
    "spreadsheet_path": TASK,
}


@pytest.fixture
def task(tmp_path):
    data_root = tmp_path / "data"
    task_dir = data_root / TASK
    task_dir.mkdir(parents=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["A1"] = 2
    ws["A2"] = 3
    wb.save(task_dir / f"1_{TASK}_init.xlsx")
    ws["B1"] = 5
    wb.save(task_dir / f"1_{TASK}_golden.xlsx")

    # The correct answer, left by an earlier run that was interrupted.
    out_root = tmp_path / "out"
    stale = out_root / "predictions" / TASK / "1_pred.xlsx"
    stale.parent.mkdir(parents=True)
    wb.save(stale)
    return str(data_root), str(out_root), stale


def _react(data_root, out_root, items=None):
    return rollout.run_spreadsheet_batch(items or [dict(ITEM)], data_root, out_root, "", max_turns=1, max_api_workers=1)


def _codegen(data_root, out_root, items=None, mode="single"):
    return rollout.run_spreadsheet_batch_codegen(
        items or [dict(ITEM)], data_root, out_root, "", mode=mode, max_api_workers=1
    )


def _agent_returns(monkeypatch, code: str) -> None:
    result = {"code": code, "raw": "", "n_turns": 1}
    monkeypatch.setattr(codegen_agent, "run_single", lambda **kwargs: result)
    monkeypatch.setattr(codegen_agent, "run_multi", lambda **kwargs: result)


def _agents_write_correct_answer(monkeypatch, data_root) -> None:
    golden = os.path.join(data_root, TASK, f"1_{TASK}_golden.xlsx")
    _agent_returns(monkeypatch, f"import shutil\nshutil.copy({golden!r}, OUTPUT_PATH)\n")

    def react(**kwargs):
        shutil.copy(golden, kwargs["output_path"])
        return {"n_turns": 1}

    monkeypatch.setattr(rollout, "run_react", react)


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_codegen_scores_the_new_code_not_a_stale_prediction(task, monkeypatch, mode):
    data_root, out_root, pred = task
    _agent_returns(
        monkeypatch,
        "import openpyxl\nwb = openpyxl.load_workbook(INPUT_PATH)\nwb['Sheet1']['B1'] = 999\nwb.save(OUTPUT_PATH)\n",
    )

    [result] = _codegen(data_root, out_root, mode=mode)

    assert result["hard"] == 0
    assert "gt=5 pred=999" in result["fail_reason"]
    assert openpyxl.load_workbook(pred)["Sheet1"]["B1"].value == 999


def test_codegen_exec_error_is_not_hidden_by_a_stale_prediction(task, monkeypatch):
    data_root, out_root, pred = task
    _agent_returns(monkeypatch, "raise ValueError('new code is broken')\n")

    [result] = _codegen(data_root, out_root)

    assert result["hard"] == 0
    assert result["exec_ok"] is False
    assert result["fail_reason"].startswith("exec-error:")
    assert "new code is broken" in result["fail_reason"]
    assert not pred.exists()


def test_react_agent_that_writes_nothing_is_not_scored_on_a_stale_prediction(task, monkeypatch):
    data_root, out_root, pred = task
    monkeypatch.setattr(rollout, "run_react", lambda **kwargs: {"n_turns": 1})

    [result] = _react(data_root, out_root)

    assert result["hard"] == 0
    assert result["fail_reason"] == "output-not-found"
    assert not pred.exists()


def test_react_does_not_reuse_an_earlier_runs_solution_for_other_cases(task, monkeypatch):
    data_root, out_root, pred = task
    case_dir = os.path.join(data_root, TASK)
    for kind in ("init", "golden"):
        shutil.copy(
            os.path.join(case_dir, f"1_{TASK}_{kind}.xlsx"),
            os.path.join(case_dir, f"2_{TASK}_{kind}.xlsx"),
        )
    # A correct solution.py from the earlier run.
    (pred.parent / "solution.py").write_text(
        "import openpyxl\n"
        "wb = openpyxl.load_workbook(INPUT_PATH)\n"
        "ws = wb['Sheet1']\n"
        "ws['B1'] = ws['A1'].value + ws['A2'].value\n"
        "wb.save(OUTPUT_PATH)\n"
    )

    def _agent_writes_output_only(**kwargs):
        shutil.copy(os.path.join(case_dir, f"1_{TASK}_golden.xlsx"), kwargs["output_path"])
        return {"n_turns": 1}

    monkeypatch.setattr(rollout, "run_react", _agent_writes_output_only)

    [result] = _react(data_root, out_root)

    assert result["hard"] == 0
    assert result["fail_reason"] == "no-solution-py-for-other-cases"


def test_single_case_react_can_run_with_a_directory_named_solution_py(task, monkeypatch):
    data_root, out_root, pred = task
    solution = pred.with_name("solution.py")
    solution.mkdir()
    _agents_write_correct_answer(monkeypatch, data_root)

    [result] = _react(data_root, out_root)

    assert result["hard"] == 1
    assert solution.is_dir()


@pytest.mark.parametrize("runner", [_react, _codegen])
def test_linked_task_folder_keeps_the_other_tasks_files(task, monkeypatch, runner):
    data_root, out_root, pred = task
    other = pred.parent.with_name("T2")
    os.rename(pred.parent, other)
    try:
        os.symlink(other, pred.parent, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are not available on this host")

    def _agent_fails(**kwargs):
        raise RuntimeError("model call failed")

    monkeypatch.setattr(rollout, "run_react", _agent_fails)
    monkeypatch.setattr(codegen_agent, "run_single", _agent_fails)

    runner(data_root, out_root)

    assert (other / "1_pred.xlsx").exists()


def test_task_folder_under_a_linked_output_folder_is_still_cleaned(task, monkeypatch):
    data_root, out_root, pred = task
    real_out = out_root + "-real"
    os.rename(out_root, real_out)
    try:
        os.symlink(real_out, out_root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are not available on this host")
    _agent_returns(monkeypatch, "raise ValueError('new code is broken')\n")

    [result] = _codegen(data_root, out_root)

    assert result["hard"] == 0
    assert result["fail_reason"].startswith("exec-error:")
    assert not pred.exists()


@pytest.mark.parametrize("runner", [_react, _codegen])
def test_repeated_id_keeps_the_first_runs_workbook(task, monkeypatch, runner):
    # Both rows share one task folder. The earlier run's answer was wrong.
    data_root, out_root, pred = task
    wb = openpyxl.load_workbook(pred)
    wb["Sheet1"]["B1"] = 999
    wb.save(pred)
    golden = os.path.join(data_root, TASK, f"1_{TASK}_golden.xlsx")
    calls = []

    def _agent(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1:
            raise RuntimeError("model call failed")
        if runner is _react:
            shutil.copy(golden, kwargs["output_path"])
            return {"n_turns": 1}
        return {
            "code": "import shutil\nshutil.copy(" + repr(golden) + ", OUTPUT_PATH)\n",
            "raw": "",
            "n_turns": 1,
        }

    monkeypatch.setattr(rollout, "run_react", _agent)
    monkeypatch.setattr(codegen_agent, "run_single", _agent)

    results = runner(data_root, out_root, items=[dict(ITEM), dict(ITEM)])

    # Results come back in completion order.
    assert sorted(r["hard"] for r in results) == [0, 1]
    assert openpyxl.load_workbook(pred)["Sheet1"]["B1"].value == 5


@pytest.mark.parametrize("runner", [_react, _codegen])
def test_a_file_that_cannot_be_removed_fails_only_its_task(task, monkeypatch, runner):
    data_root, out_root, pred = task
    pred.unlink()
    pred.mkdir()
    _agents_write_correct_answer(monkeypatch, data_root)

    results = runner(data_root, out_root, items=[dict(ITEM), dict(ITEM, id="T2")])

    by_id = {r["id"]: r for r in results}
    assert by_id[TASK]["hard"] == 0
    assert "1_pred.xlsx" in by_id[TASK]["fail_reason"]
    assert by_id[TASK]["instruction_type"] == ITEM["instruction_type"]
    assert by_id[TASK]["task_type"] == "cell_level"
    assert by_id["T2"]["hard"] == 1


@pytest.mark.parametrize("runner", [_react, _codegen])
@pytest.mark.parametrize(
    ("bad_field", "error_type"),
    [("spreadsheet_path", "TypeError"), ("instruction", "KeyError")],
)
def test_invalid_task_data_leaves_its_workbook_and_other_tasks_run(task, monkeypatch, runner, bad_field, error_type):
    data_root, out_root, pred = task
    old_output = pred.read_bytes()
    bad_item = dict(ITEM)
    if bad_field == "spreadsheet_path":
        bad_item[bad_field] = None
    else:
        del bad_item[bad_field]
    _agents_write_correct_answer(monkeypatch, data_root)

    results = runner(data_root, out_root, items=[bad_item, dict(ITEM, id="T2")])

    by_id = {r["id"]: r for r in results}
    assert by_id[TASK]["hard"] == 0
    assert error_type in by_id[TASK]["fail_reason"]
    assert by_id["T2"]["hard"] == 1
    assert pred.read_bytes() == old_output


@pytest.mark.parametrize("runner", [rollout.run_spreadsheet_batch, rollout.run_spreadsheet_batch_codegen])
def test_invalid_worker_count_leaves_workbook_in_place(task, runner):
    data_root, out_root, pred = task

    with pytest.raises(ValueError, match="max_workers"):
        runner([dict(ITEM)], data_root, out_root, "", max_api_workers=0)

    assert pred.exists()


def test_stale_prediction_with_other_letter_case_is_removed(task, monkeypatch):
    data_root, out_root, pred = task
    upper = pred.with_name("1_PRED.XLSX")
    os.rename(pred, upper)
    if not pred.exists():
        pytest.skip("file names are case-sensitive here")
    _agent_returns(monkeypatch, "raise ValueError('new code is broken')\n")

    [result] = _codegen(data_root, out_root)

    assert result["hard"] == 0
    assert result["fail_reason"].startswith("exec-error:")
    assert not upper.exists()


@pytest.mark.parametrize("runner", [_react, _codegen])
def test_task_without_test_cases_keeps_its_folder(task, monkeypatch, runner):
    data_root, out_root, pred = task
    solution = pred.with_name("solution.py")
    solution.write_text("")
    shutil.rmtree(os.path.join(data_root, TASK))

    [result] = runner(data_root, out_root)

    assert result["fail_reason"] == "no-test-cases"
    assert pred.exists()
    assert solution.exists()


def test_resume_keeps_a_finished_tasks_workbook(task, monkeypatch):
    data_root, out_root, pred = task
    if not (pred.parent.parent / TASK.lower() / pred.name).exists():
        pytest.skip("file names are case-sensitive here")
    with open(os.path.join(out_root, "results.jsonl"), "w") as f:
        f.write(json.dumps({"id": TASK, "hard": 1}) + "\n")
    _agent_returns(monkeypatch, "raise ValueError('new code is broken')\n")

    _codegen(data_root, out_root, items=[dict(ITEM), dict(ITEM, id=TASK.lower())])

    assert openpyxl.load_workbook(pred)["Sheet1"]["B1"].value == 5


@pytest.mark.parametrize("pending_id", [TASK.lower(), f"{TASK}."])
def test_resume_cleans_a_separate_folder_with_a_similar_name(task, monkeypatch, pending_id):
    data_root, out_root, pred = task
    pending_dir = pred.parent.with_name(pending_id)
    if pending_dir.exists():
        pytest.skip("these names alias one directory on this filesystem")
    pending_dir.mkdir()
    pending_pred = pending_dir / pred.name
    shutil.copy(pred, pending_pred)
    with open(os.path.join(out_root, "results.jsonl"), "w") as f:
        f.write(json.dumps({"id": TASK, "hard": 1}) + "\n")
    _agent_returns(monkeypatch, "raise ValueError('new code is broken')\n")

    results = _codegen(data_root, out_root, items=[dict(ITEM), dict(ITEM, id=pending_id)])

    by_id = {r["id"]: r for r in results}
    assert by_id[TASK]["hard"] == 1
    assert by_id[pending_id]["hard"] == 0
    assert pred.exists()
    assert not pending_pred.exists()


@pytest.mark.parametrize("runner", [_react, _codegen])
@pytest.mark.parametrize("file_ids", [True, False], ids=["file-ids", "resolved-path"])
def test_resume_keeps_the_target_of_a_finished_tasks_linked_folder(task, monkeypatch, runner, file_ids):
    data_root, out_root, pred = task
    completed = pred.parent.with_name("T2")
    try:
        os.symlink(pred.parent, completed, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are not available on this host")
    if not file_ids:
        monkeypatch.setattr(rollout, "_directory_identity", lambda info: None, raising=False)
    with open(os.path.join(out_root, "results.jsonl"), "w") as f:
        f.write(json.dumps({"id": "T2", "hard": 1}) + "\n")

    def unavailable(**kwargs):
        raise RuntimeError("model call failed")

    monkeypatch.setattr(codegen_agent, "run_single", unavailable)
    monkeypatch.setattr(rollout, "run_react", unavailable)

    results = runner(data_root, out_root, items=[dict(ITEM), dict(ITEM, id="T2")])

    assert {r["id"]: r["hard"] for r in results} == {"T2": 1, TASK: 0}
    assert (completed / pred.name).exists()


@pytest.mark.parametrize("mode", ["single", "multi", "react"])
def test_adapter_resumes_missing_cases_before_reporting_accuracy(task, monkeypatch, mode):
    from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter
    from skillopt.utils import compute_score

    data_root, out_root, pred = task
    completed = {"id": "T2", "hard": 1, "soft": 1.0}
    path = pred.parents[2] / "results.jsonl"
    path.write_text(json.dumps(completed) + "\n", encoding="utf-8")
    calls = []

    def wrong_answer(**kwargs):
        calls.append(1)
        return {"n_turns": 1, "code": "raise ValueError('wrong answer')", "raw": ""}

    monkeypatch.setattr(codegen_agent, "run_single", wrong_answer)
    monkeypatch.setattr(codegen_agent, "run_multi", wrong_answer)
    monkeypatch.setattr(rollout, "run_react", wrong_answer)
    adapter = SpreadsheetBenchAdapter(mode=mode, data_root=data_root, workers=1)
    items = [dict(ITEM, id="T2"), dict(ITEM)]

    for _ in range(2):
        rows = adapter.rollout(items, "", out_root)
        assert compute_score(rows) == (0.5, 0.5)
        assert {r["id"]: r["hard"] for r in rows} == {"T2": 1, TASK: 0}
        assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == rows
    assert len(calls) == 1
