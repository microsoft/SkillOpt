"""A malformed or non-object tool argument does not end an OfficeQA attempt.

``process_one`` parsed each tool call's arguments with ``json.loads`` and had no
local error handling. Malformed JSON raised JSONDecodeError, and valid JSON that
is not an object (an array, a string or ``null``) reached ``run_tool``, where
``.get`` raised AttributeError. Either exception left the tool loop and was
recorded as the attempt's error, so the model's next reply was never read.
Such arguments now become an empty dict, and the loop continues.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from skillopt.envs.officeqa import rollout as ro

ITEM = {"id": "q1", "question": "What is revenue?", "ground_truth": "42", "source_files": []}


def _tool_call(arguments):
    return SimpleNamespace(
        id="c1",
        function=SimpleNamespace(name="glob", arguments=arguments),
        model_dump=lambda mode="json": {
            "id": "c1",
            "type": "function",
            "function": {"name": "glob", "arguments": arguments},
        },
    )


def _scripted_chat(replies):
    remaining = iter(replies)

    def fake_chat(**kwargs):
        content, tool_calls = next(remaining)
        return SimpleNamespace(content=content, tool_calls=tool_calls), None

    return fake_chat


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run one OfficeQA item with the model and the document tools replaced."""
    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setattr(ro, "resolve_docs_roots", lambda data_dirs: [str(docs)])
    monkeypatch.setattr(ro, "resolve_candidate_files", lambda source_files, roots: [])
    monkeypatch.setattr(ro, "build_oracle_parsed_pages_context", lambda *a, **k: "")

    tool_runs: list = []

    def fake_run_tool(name, arguments, **kwargs):
        tool_runs.append((name, arguments))
        return name, "[no matches]"

    monkeypatch.setattr(ro, "run_tool", fake_run_tool)

    def run_item(first_arguments):
        monkeypatch.setattr(
            ro,
            "chat_target_messages",
            _scripted_chat(
                [
                    ("", [_tool_call(first_arguments)]),
                    ("<answer>42</answer>", None),
                ]
            ),
        )
        out = ro.process_one(
            dict(ITEM),
            str(tmp_path / "out"),
            "",
            max_tool_turns=3,
            use_local_tools=True,
            data_dirs=[str(docs)],
        )
        return out, tool_runs

    return run_item


def test_malformed_json_arguments_do_not_end_the_attempt(run):
    result, tool_runs = run('{"pattern": "*.txt"')

    assert result["fail_reason"] == ""
    assert tool_runs == [("glob", {})]
    assert result["hard"] == 1


@pytest.mark.parametrize("arguments", ['["*.txt"]', '"*.txt"', "null", "42"])
def test_non_object_arguments_do_not_end_the_attempt(run, arguments):
    result, tool_runs = run(arguments)

    assert result["fail_reason"] == ""
    assert tool_runs == [("glob", {})]
    assert result["hard"] == 1


def test_object_arguments_are_passed_to_the_tool_unchanged(run):
    result, tool_runs = run('{"pattern": "*.txt"}')

    assert result["fail_reason"] == ""
    assert tool_runs == [("glob", {"pattern": "*.txt"})]
    assert result["hard"] == 1
