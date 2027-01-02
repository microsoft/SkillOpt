"""The OfficeQA grep tool offers regex only when enabled, and bounds what a regex can do."""

import time

import pytest

from skillopt.envs.officeqa.rollout import _TOOL_SCHEMAS, _tool_schemas
from skillopt.envs.officeqa.tool_runtime import run_tool


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text(
        "Total Revenue 1941 was 1,200\n"
        "unrelated line\n"
        "REVENUE 1942 was 1,350\n",
        encoding="utf-8",
    )
    return str(path)


def _grep(doc_path, arguments, grep_regex=False, root=None):
    return run_tool(
        "grep",
        {"path": doc_path, **arguments},
        allowed_roots=[root] if root else [],
        allowed_files=[],
        grep_regex=grep_regex,
    )


def _roots(doc_path):
    import os

    return os.path.dirname(doc_path)


def test_literal_grep_is_unchanged_by_default(doc):
    cmd, obs = _grep(doc, {"pattern": "Revenue"}, root=_roots(doc))
    assert cmd == f"grep(pattern='revenue', path={doc!r})"
    assert obs == "1: Total Revenue 1941 was 1,200\n3: REVENUE 1942 was 1,350"


def test_regex_argument_is_ignored_when_the_option_is_off(doc):
    cmd, obs = _grep(doc, {"pattern": r"rev\w+ 194\d", "regex": True}, root=_roots(doc))
    assert cmd == f"grep(pattern='rev\\\\w+ 194\\\\d', path={doc!r})"
    assert obs == "[no matches]"


def test_regex_matches_case_insensitively_when_enabled(doc):
    cmd, obs = _grep(doc, {"pattern": r"rev\w+ 194\d", "regex": True}, grep_regex=True, root=_roots(doc))
    assert cmd.endswith(", regex=True)")
    assert obs == "1: Total Revenue 1941 was 1,200\n3: REVENUE 1942 was 1,350"


def test_regex_flag_must_be_a_boolean(doc):
    _, obs = _grep(doc, {"pattern": "rev", "regex": "true"}, grep_regex=True, root=_roots(doc))
    assert obs == "[grep error: regex must be a boolean]"


def test_invalid_regex_returns_an_observation(doc):
    _, obs = _grep(doc, {"pattern": "(unclosed", "regex": True}, grep_regex=True, root=_roots(doc))
    assert obs.startswith("[grep error: invalid regex:")


def test_overlong_pattern_is_rejected(doc):
    _, obs = _grep(doc, {"pattern": "a" * 300, "regex": True}, grep_regex=True, root=_roots(doc))
    assert obs == "[grep error: regex is longer than 256 characters]"


def test_catastrophic_pattern_is_stopped_by_the_time_limit(tmp_path):
    path = tmp_path / "table.txt"
    path.write_text("1,234,567,890,123,456,789,012,345,678,901,234,567,890,123,456,789,012,345,6\n", encoding="utf-8")
    started = time.monotonic()
    _, obs = _grep(str(path), {"pattern": r"(\d+,?)+\.\d", "regex": True}, grep_regex=True, root=str(tmp_path))
    elapsed = time.monotonic() - started
    assert obs == "[grep error: regex timed out after 2s]"
    assert elapsed < 4


def test_match_limit_is_reported_and_not_shown_as_no_matches(tmp_path):
    path = tmp_path / "many.txt"
    path.write_text("".join(f"hit {i}\n" for i in range(25)), encoding="utf-8")
    _, obs = _grep(str(path), {"pattern": r"hit \d+", "regex": True}, grep_regex=True, root=str(tmp_path))
    lines = obs.splitlines()
    assert len(lines) == 21
    assert lines[-1] == "[stopped after 20 matches]"


def test_long_matching_line_is_cut_with_a_marker(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("x" * 5000 + "\n", encoding="utf-8")
    _, obs = _grep(str(path), {"pattern": r"x+", "regex": True}, grep_regex=True, root=str(tmp_path))
    lines = obs.splitlines()
    assert lines[0].startswith("1: ") and len(lines[0]) == len("1: ") + 4000
    assert lines[-1] == "[some lines cut at 4000 characters]"


def test_schema_offers_regex_only_when_enabled():
    off = _tool_schemas(False)
    on = _tool_schemas(True)
    off_grep = next(s for s in off if s["function"]["name"] == "grep")
    on_grep = next(s for s in on if s["function"]["name"] == "grep")
    assert "regex" not in off_grep["function"]["parameters"]["properties"]
    assert on_grep["function"]["parameters"]["properties"]["regex"]["type"] == "boolean"
    assert "regex" not in next(s for s in _TOOL_SCHEMAS if s["function"]["name"] == "grep")["function"]["parameters"]["properties"]
