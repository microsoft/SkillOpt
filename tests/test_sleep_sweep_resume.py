"""Regression tests for interrupted SkillOpt-Sleep sweeps."""

import json

import pytest

from skillopt_sleep.experiments import gbrain_bench, report, sweep


def _write_seed_data(root):
    judge = {"kind": "rule", "checks": [{"op": "contains", "arg": "x"}]}
    for seed in ("brief-writer", "advisor"):
        sub = root / gbrain_bench.SEED_DIRS.get(seed, seed)
        sub.mkdir(parents=True, exist_ok=True)
        for name, count in (("benchmark.jsonl", 8), ("held-out.jsonl", 2)):
            rows = [{"task_id": f"{name}-{i}", "task": "t", "judge": judge}
                    for i in range(count)]
            (sub / name).write_text("\n".join(map(json.dumps, rows)) + "\n")


@pytest.mark.parametrize("tail", [b"", b"\n", b"\r\n", b"\r", b'\n{"cfg":', b'\n{"error":"\xe2\x82'])
def test_resume_preserves_completed_rows_and_skips_them_next_time(tmp_path, monkeypatch, tail):
    _write_seed_data(tmp_path)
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


def test_sweep_records_input_error_when_test_split_missing(tmp_path, monkeypatch):
    sub = tmp_path / gbrain_bench.SEED_DIRS["brief-writer"]
    sub.mkdir()
    judge = {"kind": "rule", "checks": [{"op": "contains", "arg": "x"}]}
    rows = [{"task_id": str(i), "task": "t", "judge": judge} for i in range(4)]
    (sub / "benchmark.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    out = tmp_path / "sweep.jsonl"
    monkeypatch.setitem(sweep.PLANS, "quick", [sweep._direct_cfg("mock", "", "brief-writer", 1)])
    assert sweep.main(["--data-root", str(tmp_path), "--out", str(out)]) == 0
    (row,) = report._load(str(out))
    assert "ValueError" in row["error"] and "test" in row["error"]
