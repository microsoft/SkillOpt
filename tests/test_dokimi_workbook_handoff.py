# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Exercise the verifier-owned workbook snapshot with ordinary solver outputs."""
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import openpyxl
import pytest

from skillopt.envs.spreadsheetbench import evaluator


@pytest.mark.parametrize(("solution", "verdict"), [
    ("import shutil; shutil.copyfile('input.xlsx', 'output.xlsx')", (True, "pass")),
    ("pass", (False, "invalid_output")),
    ("open('output.xlsx', 'wb').write(b'bad workbook')", (False, "workbook_mismatch")),
])
def test_workbook_handoff(tmp_path, monkeypatch, solution, verdict):
    assets = Path(__file__).resolve().parents[1] / "configs/dokimi/spreadsheetbench"
    monkeypatch.setitem(sys.modules, "evaluator", evaluator)
    run_case = runpy.run_path(str(assets / "verify.py"))["run_case"]
    monkeypatch.setitem(run_case.__globals__, "APP", tmp_path)
    monkeypatch.setitem(run_case.__globals__, "TESTS", tmp_path)
    shutil.copy(assets / "read_output.py", tmp_path)
    case = tmp_path / "case"
    case.mkdir()
    workbook = openpyxl.Workbook()
    workbook.active["A1"] = "result"
    workbook.save(case / "input.xlsx")
    shutil.copy(case / "input.xlsx", case / "answer.xlsx")
    (tmp_path / "solution.py").write_text(solution)

    # Offline CI can run as an ordinary user. Check both UID requests while
    # executing the real solver, reader and comparator as the test user.
    monkeypatch.setattr(os, "chown", lambda *args: None)
    real_run = subprocess.run

    def as_test_user(args, **kwargs):
        assert kwargs.pop("user") == kwargs.pop("group") == 65534
        assert kwargs.pop("extra_groups") == []
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", as_test_user)
    assert run_case("case", "A1") == verdict


def test_solution_symlink_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "evaluator", evaluator)
    assets = Path(__file__).resolve().parents[1] / "configs/dokimi/spreadsheetbench"
    run_case = runpy.run_path(str(assets / "verify.py"))["run_case"]
    monkeypatch.setitem(run_case.__globals__, "APP", tmp_path)
    (tmp_path / "solution.py").symlink_to(assets / "verify.py")
    assert run_case("case", "A1") == (False, "missing_solution")
