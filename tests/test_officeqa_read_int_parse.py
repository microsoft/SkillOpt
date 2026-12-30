"""Invalid start and limit values in the OfficeQA read tool return an observation."""

from __future__ import annotations

import pytest

from skillopt.envs.officeqa.tool_runtime import run_tool


@pytest.fixture
def doc_path(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    path = root / "bulletin.txt"
    path.write_text("Line 1\nLine 2\nLine 3\n", encoding="utf-8")
    return str(root), str(path)


def _run_read(arguments, root):
    return run_tool("read", arguments, allowed_roots=[root], allowed_files=[])[1]


@pytest.mark.parametrize(
    "bad_args",
    [
        {"start": "abc"},
        {"limit": "many"},
        {"start": ["1"]},
        {"start": []},
        {"limit": {"n": 5}},
        {"limit": {}},
        {"start": float("inf")},
        {"limit": float("nan")},
        {"start": True},
        {"limit": False},
    ],
)
def test_read_with_non_integer_start_or_limit_returns_error(doc_path, bad_args):
    root, path = doc_path
    observation = _run_read({"path": path, **bad_args}, root)

    assert observation == "[read error: start and limit must be integers]"


def test_read_with_valid_start_and_limit_still_reads_excerpt(doc_path):
    root, path = doc_path

    assert _run_read({"path": path, "start": "2", "limit": "1"}, root) == "Line 2\n"
    assert _run_read({"path": path, "start": 0, "limit": 0}, root) == "Line 1\nLine 2\nLine 3\n"
    assert _run_read({"path": path, "start": -3, "limit": 2}, root) == "Line 1\nLine 2\n"
