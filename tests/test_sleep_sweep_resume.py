"""Regression tests for interrupted SkillOpt-Sleep sweeps."""

import pytest

from skillopt_sleep.experiments import report, sweep


@pytest.mark.parametrize("tail", [b"", b"\n", b"\r\n", b"\r", b'\n{"cfg":', b'\n{"error":"\xe2\x82'])
def test_resume_preserves_completed_rows_and_skips_them_next_time(tmp_path, monkeypatch, tail):
    first = sweep._direct_cfg("mock", "", "brief-writer", 1)
    second = sweep._direct_cfg("mock", "", "advisor", 1)
    out = tmp_path / "sweep.jsonl"
    args = ["--data-root", str(tmp_path), "--out", str(out)]

    monkeypatch.setitem(sweep.PLANS, "quick", [first])
    assert sweep.main(args) == 0
    original = out.read_bytes().rstrip(b"\r\n") + tail
    out.write_bytes(original)

    monkeypatch.setitem(sweep.PLANS, "quick", [first, second])
    assert sweep.main(args) == 0
    resumed = out.read_bytes()
    assert resumed.startswith(original)
    assert resumed.count(b"\n") == 2 + int(b"{" in tail)
    rows = report._load(str(out))
    assert [row["cfg"] for row in rows] == [first, second]
    assert all("error" not in row for row in rows)

    assert sweep.main(args) == 0
    assert out.read_bytes() == resumed
