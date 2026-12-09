"""ReAct auto-verify finds the output workbook named by solution.py.

``solution.py`` runs with its work directory as the working directory, so a
relative OUTPUT_PATH is relative to that directory. Before the fix,
``_auto_verify`` also kept the text after a closing quote (a trailing comment)
as part of the path, and it resolved a relative path against the process
working directory. Either case made a correct solution report
"Output file not found".
"""

from __future__ import annotations

import pytest

openpyxl = pytest.importorskip("openpyxl")

from skillopt.envs.spreadsheetbench.react_agent import _auto_verify  # noqa: E402

FOUND = "[AUTO-VERIFY] Output file exists"
NOT_FOUND = "Output file not found"


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    """A work directory with out/result.xlsx, and a process cwd elsewhere."""
    work = tmp_path / "work"
    (work / "out").mkdir(parents=True)
    wb = openpyxl.Workbook()
    wb.active["A1"] = 1
    wb.save(work / "out" / "result.xlsx")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return work


def _write_solution(work, line):
    (work / "solution.py").write_text(line + "\nprint('done')\n", encoding="utf-8")


@pytest.mark.parametrize(
    "line",
    [
        'OUTPUT_PATH = "out/result.xlsx"',
        "OUTPUT_PATH = 'out/result.xlsx'",
        'OUTPUT_PATH = "out/result.xlsx"  # saved here',
        "OUTPUT_PATH = 'out/result.xlsx'  # the answer workbook",
        "OUTPUT_PATH = out/result.xlsx",
        "OUTPUT_PATH = out/result.xlsx  # unquoted with comment",
    ],
)
def test_relative_output_path_is_found(work_dir, line):
    _write_solution(work_dir, line)

    report = _auto_verify(str(work_dir))

    assert FOUND in report
    assert NOT_FOUND not in report


def test_absolute_output_path_with_comment_is_found(work_dir):
    absolute = work_dir / "out" / "result.xlsx"
    _write_solution(work_dir, f"OUTPUT_PATH = '{absolute}'  # saved here")

    report = _auto_verify(str(work_dir))

    assert FOUND in report
    assert NOT_FOUND not in report


def test_missing_output_still_reports_a_warning(work_dir):
    _write_solution(work_dir, 'OUTPUT_PATH = "out/missing.xlsx"  # not written')

    report = _auto_verify(str(work_dir))

    assert NOT_FOUND in report
    assert FOUND not in report
