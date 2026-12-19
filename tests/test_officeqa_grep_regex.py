"""The OfficeQA grep tool accepts a regular expression when ``regex`` is true.

By default ``grep`` matches a literal, case-insensitive substring, and that is
unchanged. With ``"regex": true`` the pattern is a case-insensitive regular
expression. An invalid regular expression returns a tool error observation
instead of raising.
"""

from __future__ import annotations

import pytest

from skillopt.envs.officeqa import rollout
from skillopt.envs.officeqa.tool_runtime import run_tool

LINES = "Total revenue for 1941 was 1,234.\nNet income 56 and expenses.\nREVENUE by quarter: 7.\n"


@pytest.fixture
def doc(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    path = root / "bulletin.txt"
    path.write_text(LINES, encoding="utf-8")
    return str(root), str(path)


def _grep(doc, arguments):
    root, path = doc
    return run_tool("grep", {"path": path, **arguments}, allowed_roots=[root], allowed_files=[])[1]


def test_literal_pattern_is_unchanged_by_default(doc):
    assert _grep(doc, {"pattern": "rev.nue"}) == "[no matches]"


def test_literal_pattern_is_case_insensitive(doc):
    assert "1: Total revenue for 1941" in _grep(doc, {"pattern": "REVENUE"})


def test_regex_pattern_matches_when_regex_is_true(doc):
    observation = _grep(doc, {"pattern": r"rev\w+ for \d+", "regex": True})

    assert "1: Total revenue for 1941" in observation
    assert "2:" not in observation


def test_regex_is_case_insensitive(doc):
    observation = _grep(doc, {"pattern": "revenue", "regex": True})

    assert "1: Total revenue" in observation
    assert "3: REVENUE by quarter" in observation


def test_regex_keeps_its_escapes(doc):
    # \D means "not a digit". Lowercasing the pattern would turn it into \d.
    observation = _grep(doc, {"pattern": r"net\D+\d+", "regex": True})

    assert "2: Net income 56" in observation


def test_invalid_regex_is_a_tool_error_not_an_exception(doc):
    observation = _grep(doc, {"pattern": "(unclosed", "regex": True})

    assert observation.startswith("[grep error: invalid regex")


def test_tool_schema_declares_the_regex_option():
    grep = next(tool for tool in rollout._TOOL_SCHEMAS if tool["function"]["name"] == "grep")
    properties = grep["function"]["parameters"]["properties"]

    assert properties["regex"]["type"] == "boolean"
    assert grep["function"]["parameters"]["required"] == ["pattern", "path"]
