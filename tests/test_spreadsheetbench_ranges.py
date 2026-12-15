"""Exercise SpreadsheetBench ranges against real workbooks."""

import openpyxl
import pytest

from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks


@pytest.mark.parametrize("position", ["A1:B2", "a1:b2", "Sheet!$a$1:$B$2", "A1,b2:c2"])
def test_range_checks_the_same_cells_regardless_of_column_case(tmp_path, position):
    gold, prediction = tmp_path / "gold.xlsx", tmp_path / "prediction.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active["B2"] = 42
    workbook.save(gold)
    workbook.active["B2"] = 41
    workbook.save(prediction)

    ok, message = compare_workbooks(gold, prediction, position)
    assert not ok
    assert "Sheet!B2" in message

    workbook.active["B2"] = 42
    workbook.active["D2"] = 99
    workbook.save(prediction)
    assert compare_workbooks(gold, prediction, position) == (True, "")
