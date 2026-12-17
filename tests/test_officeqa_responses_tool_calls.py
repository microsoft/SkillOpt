"""Tool calls from a Responses-API target must look like Chat tool calls.

Deployments such as gpt-5.4-pro and the *-codex models go through the Responses
API. Their tool calls came back as plain dicts, so OfficeQA's tool loop, which
reads tool_call.function.name and calls tool_call.model_dump(), failed with
"'dict' object has no attribute 'model_dump'" and scored such items 0.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import skillopt.model as model
from skillopt.envs.officeqa import rollout as officeqa
from skillopt.envs.spreadsheetbench.react_agent import _assistant_tool_calls
from skillopt.model import azure_openai, backend_config

ARGUMENTS = json.dumps({"pattern": "*.txt"})
FINAL = "The total is 42. <answer>42</answer>"


class _Responses:
    """A fake Responses client: first a tool call, then the final answer."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            call = SimpleNamespace(type="function_call", call_id="call_1", id="fc_1", name="glob", arguments=ARGUMENTS)
            return SimpleNamespace(output=[call], output_text="", usage=None)
        part = SimpleNamespace(type="output_text", text=FINAL)
        message = SimpleNamespace(type="message", content=[part])
        return SimpleNamespace(output=[message], output_text=FINAL, usage=None)


@pytest.fixture
def responses_target(monkeypatch):
    responses = _Responses()
    monkeypatch.setattr(backend_config, "TARGET_BACKEND", "openai_chat")
    monkeypatch.setattr(azure_openai, "TARGET_DEPLOYMENT", "gpt-5.4-pro")
    monkeypatch.setattr(azure_openai, "get_target_client", lambda: SimpleNamespace(responses=responses))
    model.reset_token_tracker()
    yield responses
    model.reset_token_tracker()


def test_officeqa_tool_loop_runs_on_a_responses_deployment(tmp_path, responses_target):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bulletin.txt").write_text("Total receipts: 42\n", encoding="utf-8")
    item = {"id": "q1", "question": "What were total receipts?", "source_files": ["bulletin.txt"], "ground_truth": "42"}

    result = officeqa.process_one(item, str(tmp_path / "out"), "", data_dirs=[str(docs)], max_tool_turns=3)

    assert result["fail_reason"] == ""
    assert result["predicted_answer"] == "42"
    # The second request sends the call and its output back in Responses form.
    sent = responses_target.requests[1]["input"]
    assert {"type": "function_call", "call_id": "call_1", "name": "glob", "arguments": ARGUMENTS} in sent
    outputs = [e["output"] for e in sent if e.get("type") == "function_call_output" and e["call_id"] == "call_1"]
    assert len(outputs) == 1 and "bulletin.txt" in outputs[0]  # glob's real result


def test_react_agent_still_gets_chat_shaped_tool_calls(responses_target):
    message, _ = azure_openai.chat_target_messages([{"role": "user", "content": "x"}], return_message=True, retries=1)

    assert _assistant_tool_calls(message) == [
        {"id": "call_1", "type": "function", "function": {"name": "glob", "arguments": ARGUMENTS}}
    ]
