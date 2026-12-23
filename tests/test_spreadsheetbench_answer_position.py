import pytest

openpyxl = pytest.importorskip("openpyxl")

from skillopt.envs.spreadsheetbench import codegen_agent  # noqa: E402
from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks  # noqa: E402
from skillopt.envs.spreadsheetbench.rollout import (  # noqa: E402
    _auto_verify_output,
    process_one_codegen,
)


@pytest.mark.parametrize("sheet", ["Sales, Q1", "O'Brien", "Total!", "Sales Data"])
def test_quoted_sheet_in_score_and_feedback(tmp_path, sheet):
    gold, pred = tmp_path / "gold.xlsx", tmp_path / "pred.xlsx"
    wb = openpyxl.Workbook()
    wb.active["A1"] = 1
    ws = wb.create_sheet(sheet)
    ws["B2"] = 42
    wb.save(gold)
    location = openpyxl.utils.quote_sheetname(sheet)
    position = f"A1, {location}!B2:B3"
    assert compare_workbooks(gold, gold, position) == (True, "")

    ws["B2"] = 7
    wb.save(pred)
    ok, reason = compare_workbooks(gold, pred, position)
    assert not ok
    assert f"{sheet}!B2" in reason
    report = _auto_verify_output(pred, gold, position)
    assert f"{sheet}!B2: got=7, expected=42 ✗" in report


@pytest.mark.parametrize("sheet", ["Sales", "Sales, Q1"])
def test_answer_sheet_applies_to_every_range(tmp_path, monkeypatch, sheet):
    wb = openpyxl.Workbook()
    ws = wb.create_sheet(sheet)
    ws["A1"] = 1
    wb.save(tmp_path / "initial.xlsx")
    ws["B2"] = 42
    wb.save(tmp_path / "golden.xlsx")

    def predict(output_path, **kwargs):
        ws["B2"] = 7
        wb.save(output_path)
        return {"code": "# prediction already saved"}

    monkeypatch.setattr(codegen_agent, "run_single", predict)
    item = {
        "id": "sample",
        "spreadsheet_path": str(tmp_path),
        "instruction": "Update both cells",
        "answer_sheet": sheet,
        "answer_position": "A1,B2",
    }
    result = process_one_codegen(item, str(tmp_path), str(tmp_path / "out"), "")
    assert result["hard"] == 0
    assert f"{sheet}!B2" in result["cases"][0]["reason"]
