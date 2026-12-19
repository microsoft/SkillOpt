"""Packaging checks. The actual experiment uses the published xlsx files."""
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pytest

from scripts.materialize_dokimi_spreadsheetbench import REPO, _answer_position, materialize
from skillopt.envs.spreadsheetbench import evaluator


@pytest.fixture
def source(tmp_path):
    dataset = tmp_path / "source"
    records = []
    for split in ("train", "val", "test"):
        source = REPO / "data/spreadsheetbench_id_split" / split / "items.json"
        row = json.loads(source.read_text())[0]
        records.append(dict(row, instruction="Example", answer_position="C1", answer_sheet="Data"))
        directory = dataset / row["spreadsheet_path"]
        directory.mkdir(parents=True)
        for case in (1, 2):
            for suffix in ("input", "answer"):
                wb = openpyxl.Workbook()
                wb.active.title = "Data"
                wb.active["C1"] = f"{case} {suffix}"
                wb.save(directory / f"{case}_{row['id']}_{suffix}.xlsx")
    (dataset / "dataset.json").write_text(json.dumps(records))
    return dataset, records


def test_public_split_membership_and_hidden_files(tmp_path, source):
    dataset, records = source
    out = tmp_path / "experiment"
    materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
    for split, row in zip(("train", "val", "test"), records):
        part = "holdout" if split == "test" else "training"
        task = out / part / "tasks" / row["id"]
        assert [p.name for p in (task / "environment").iterdir()] == ["input.xlsx"]
        assert (task / "environment/input.xlsx").read_bytes() == (
            dataset / row["spreadsheet_path"] / f"1_{row['id']}_input.xlsx"
        ).read_bytes()
        assert json.loads((task / "tests/cases.json").read_text()) == {
            "answer_position": "Data!C1", "cases": ["1", "2"],
        }
        assert (task / "tests/2/answer.xlsx").read_bytes() == (
            dataset / row["spreadsheet_path"] / f"2_{row['id']}_answer.xlsx"
        ).read_bytes()
        assert json.loads((out / "native-splits" / split / "items.json").read_text()) == [row]
    assert json.loads((out / "training/splits/test/items.json").read_text()) == []
    assert sorted(p.name for p in (out / "holdout/tasks").iterdir()) == [records[-1]["id"]]
    original = Path(REPO, "skillopt/envs/spreadsheetbench/skills/initial.md")
    assert (out / "seed/SKILL.md").read_bytes().endswith(original.read_bytes())

@pytest.mark.parametrize("conflict", [True, False])
def test_duplicate_input_agrees_on_scored_cells(tmp_path, source, conflict):
    dataset, records = source
    row = records[-1]
    task_id = row["id"]
    directory = dataset / row["spreadsheet_path"]
    shutil.copyfile(directory / f"1_{task_id}_input.xlsx", directory / f"2_{task_id}_input.xlsx")
    for case in (1, 2):
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Data"
        sheet["A1"] = case  # Unscored cells may differ.
        sheet["C1"] = case if conflict else 5
        workbook.save(directory / f"{case}_{task_id}_answer.xlsx")
    out = tmp_path / "panel"
    if conflict:
        with pytest.raises(ValueError, match="identical input has conflicting gold"):
            materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
        assert not out.exists()
    else:
        materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
        assert len(list((out / "holdout/tasks" / task_id / "solution").glob("*.xlsx"))) == 1


def test_solution_timeout_is_a_completed_case(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "evaluator", evaluator)
    run_case = runpy.run_path(str(REPO / "configs/dokimi/spreadsheetbench/verify.py"))["run_case"]
    (tmp_path / "solution.py").touch()
    (tmp_path / "case").mkdir()
    (tmp_path / "case/input.xlsx").touch()
    monkeypatch.setitem(run_case.__globals__, "APP", tmp_path)
    monkeypatch.setitem(run_case.__globals__, "TESTS", tmp_path)
    monkeypatch.setattr(os, "chown", lambda *args: None)

    def simulate_timeout(command, **kwargs):
        assert command[:3] == ["timeout", "--signal=KILL", "40"]
        assert command[-1] == "solution.py"
        assert kwargs["user"] == kwargs["group"] == 65534
        assert (kwargs["cwd"] / "input.xlsx").stat().st_mode & 0o004
        return SimpleNamespace(returncode=-9)

    monkeypatch.setattr(subprocess, "run", simulate_timeout)
    old_umask = os.umask(0o077)
    try:
        assert run_case("case", "C1") == (False, "solution_time_limit_or_killed")
    finally:
        os.umask(old_umask)

@pytest.mark.parametrize(("task_id", "position"), [
    ("73-45", "'Sheet1'!BD2:308"),
    ("37456", "G12：J15"),
    ("283-32", "Sheet3'!A:G,'Sheet4'!A:G"),
    ("reversed", "B2:A3"),
    ("out-of-bounds", "A1:XFE5"),
    ("missing", "  "),
    ("last-empty", "A1,"),
])
def test_public_scoring_range_rejects_empty_or_malformed_cells(task_id, position):
    with pytest.raises(ValueError, match=task_id):
        _answer_position({"id": task_id, "answer_position": position})


def test_preflight_precedes_panel_creation(tmp_path, source):
    dataset, records = source
    records[-1]["answer_position"] = "A:G"
    (dataset / "dataset.json").write_text(json.dumps(records))
    # A missing output parent would fail mkdir if preflight came later.
    out = tmp_path / "absent" / "new-panel"
    with pytest.raises(ValueError, match=records[-1]["id"]):
        materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))


def test_public_scoring_range_preserves_supported_source():
    position = "'Table data'!$C$2:$F$6,'Second'!XFD1048576"
    assert _answer_position({"id": "valid", "answer_position": position}) == position


def test_lowercase_range_scores_declared_cells_in_both_panels(tmp_path, source):
    dataset, records = source
    row = records[-1]
    row["answer_position"] = "c1:c2"
    (dataset / "dataset.json").write_text(json.dumps(records))
    out = tmp_path / "panel"
    materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
    spec = out / "holdout/tasks" / row["id"] / "tests"
    position = json.loads((spec / "cases.json").read_text())["answer_position"]
    ok, reason = evaluator.compare_workbooks(spec / "2/answer.xlsx", spec / "2/input.xlsx", position)
    assert not ok and "Data!C1" in reason
    native = json.loads((out / "native-splits/test/items.json").read_text())[0]
    assert native["answer_position"] == "C1:C2"


@pytest.mark.parametrize("missing", ["input", "answer"])
def test_incomplete_pair_aborts_panel(tmp_path, source, missing):
    dataset, records = source
    row = records[-1]
    (dataset / row["spreadsheet_path"] / f"2_{row['id']}_{missing}.xlsx").unlink()
    out = tmp_path / "panel"
    with pytest.raises(ValueError, match="unmatched workbook"):
        materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
    assert not out.exists()


def test_missing_sheet_in_second_gold_aborts_panel(tmp_path, source):
    dataset, records = source
    row = records[-1]
    gold = dataset / row["spreadsheet_path"] / f"2_{row['id']}_answer.xlsx"
    openpyxl.Workbook().save(gold)
    out = tmp_path / "panel"
    with pytest.raises(ValueError, match="missing scored worksheet 'Data'"):
        materialize(dataset, out, "sha256:" + "a" * 64, (1, 1, 1))
    assert not out.exists()
