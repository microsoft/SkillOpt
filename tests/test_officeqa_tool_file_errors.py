"""The OfficeQA read and grep tools return an observation for a bad file.

``read`` and ``grep`` opened the requested file without handling errors. A
missing file raised FileNotFoundError, and a file that is not UTF-8 raised
UnicodeDecodeError. Either exception left the tool loop and ended the attempt,
so the model never saw a message it could react to. Both tools now return a
tool error observation, and the loop continues.
"""

from __future__ import annotations

import os

import pytest

from skillopt.envs.officeqa.tool_runtime import run_tool


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "bulletin.txt").write_text("Total revenue for 1941 was 1,234.\n", encoding="utf-8")
    (root / "binary.txt").write_bytes(b"\xff\xfe\x00Revenue")
    return str(root)


def _run(tool, arguments, root):
    return run_tool(tool, arguments, allowed_roots=[root], allowed_files=[])[1]


def test_read_of_a_missing_file_returns_an_observation(docs):
    observation = _run("read", {"path": os.path.join(docs, "missing.txt")}, docs)

    assert observation == "[read error: file not found]"


def test_read_of_a_non_utf8_file_returns_an_observation(docs):
    observation = _run("read", {"path": os.path.join(docs, "binary.txt")}, docs)

    assert observation == "[read error: file is not UTF-8 text]"


def test_grep_of_a_missing_file_returns_an_observation(docs):
    observation = _run("grep", {"pattern": "revenue", "path": os.path.join(docs, "missing.txt")}, docs)

    assert observation == "[grep error: file not found]"


def test_grep_of_a_non_utf8_file_returns_an_observation(docs):
    observation = _run("grep", {"pattern": "revenue", "path": os.path.join(docs, "binary.txt")}, docs)

    assert observation == "[grep error: file is not UTF-8 text]"


def test_read_of_a_readable_file_is_unchanged(docs):
    observation = _run("read", {"path": os.path.join(docs, "bulletin.txt")}, docs)

    assert "Total revenue for 1941" in observation


def test_grep_of_a_readable_file_is_unchanged(docs):
    observation = _run("grep", {"pattern": "REVENUE", "path": os.path.join(docs, "bulletin.txt")}, docs)

    assert observation == "1: Total revenue for 1941 was 1,234."
