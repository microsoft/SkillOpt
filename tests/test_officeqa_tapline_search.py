"""OfficeQA `search_mode=tapline` selection, request data boundary and evidence handling."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest

from skillopt.envs.officeqa import rollout
from skillopt.envs.officeqa import tapline_search as tapline
from skillopt.envs.officeqa.adapter import OfficeQAAdapter

ITEM = {"id": "treasury", "question": "When was the declaration signed?", "ground_truth": "1776"}
PAYLOAD = {"results": [{"url": "https://example.org/treasury?year=1776", "title": "Treasury history", "description": "The declaration was signed in 1776."}]}
KEY = "tp-test-key"


@pytest.fixture(autouse=True)
def isolated_search_config(monkeypatch):
    for name in ("OFFICEQA_CUSTOM_SEARCH_AUTH", "OFFICEQA_SEARCH_API_URL", "PARALLEL_API_KEY", "KEENABLE_API_KEY", "TAPLINE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rollout, "get_target_backend", lambda: "openai_chat")


@pytest.fixture
def transport(monkeypatch):
    """Record the HTTP requests the client sends and answer them from `behavior`."""
    requests = []
    behavior = {"payload": PAYLOAD, "status": 200, "timeout": False, "response": None}
    original_client = httpx.Client

    def handler(request):
        requests.append(request)
        if behavior["response"] is not None:
            return behavior["response"]
        if behavior["timeout"]:
            raise httpx.ReadTimeout("read timed out", request=request)
        if behavior["status"] != 200:
            return httpx.Response(behavior["status"], json={"detail": "Rate limit exceeded"})
        return httpx.Response(200, json=behavior["payload"])

    def client(**kwargs):
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(tapline.httpx, "Client", client)
    return requests, behavior


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("TAPLINE_API_KEY", KEY)


def scripted_model(monkeypatch, *, rounds=1, queries='["declaration treasury history"]'):
    calls = []

    def chat(**kwargs):
        messages = [dict(message) for message in kwargs["messages"]]
        calls.append(messages)
        if len(calls) <= rounds:
            text = f"<search_queries>{queries}</search_queries>"
        else:
            assert "https://example.org/treasury?year=1776" in messages[-1]["content"]
            assert "signed in 1776" in messages[-1]["content"]
            text = "<answer>1776</answer>"
        return SimpleNamespace(content=text), {}

    monkeypatch.setattr(rollout, "chat_target_messages", chat)
    return calls


# ── Selection: Tapline is never automatic ────────────────────────────────────

@pytest.mark.parametrize("mode", ["auto", "", None, "web", "tapline_search", "brave", "keenable", "parallel"])
def test_auto_and_other_modes_never_select_tapline(mode):
    assert rollout._normalize_search_mode(mode) != rollout._TAPLINE_SEARCH_MODE


@pytest.mark.parametrize("mode", ["tapline", "TAPLINE", " Tapline "])
def test_tapline_requires_explicit_selection(mode):
    assert rollout._normalize_search_mode(mode) == rollout._TAPLINE_SEARCH_MODE


@pytest.mark.parametrize("mode", ["auto", "offline"])
def test_fresh_config_never_calls_tapline_even_with_a_key(tmp_path, monkeypatch, transport, api_key, mode):
    docs = tmp_path / "docs"
    docs.mkdir()
    responses = iter(['<search_queries>["declaration treasury history"]</search_queries>'])
    monkeypatch.setattr(
        rollout, "chat_target_messages",
        lambda **kwargs: (SimpleNamespace(content=next(responses, "<answer>1776</answer>")), {}),
    )
    rollout.process_one(ITEM, str(tmp_path / "out"), "", search_mode=mode, use_local_tools=False, data_dirs=[str(docs)])
    assert transport[0] == []


# ── Rollout through the Brave web search endpoint ────────────────────────────

@pytest.mark.parametrize("backend", ["openai_chat", "qwen_chat"])
def test_explicit_tapline_searches_and_consumes_evidence(tmp_path, monkeypatch, transport, api_key, backend):
    monkeypatch.setattr(rollout, "get_target_backend", lambda: backend)
    calls = scripted_model(monkeypatch, rounds=2)
    adapter = OfficeQAAdapter(search_mode="tapline", workers=1, max_tool_turns=3)
    rows = adapter.rollout([ITEM], "Read evidence before answering.", str(tmp_path))
    assert rows[0]["predicted_answer"] == "1776"
    assert rows[0]["hard"] == 1
    assert len(calls) == 3
    requests, _ = transport
    assert len(requests) == 2
    for request in requests:
        assert request.method == "GET"
        assert request.url.copy_with(query=None) == httpx.URL(tapline.SEARCH_URL)
        # Documented data boundary: only the generated query leaves, never the task question.
        assert dict(request.url.params) == {"query": "declaration treasury history"}
        assert request.headers["x-api-key"] == KEY
        assert request.headers["user-agent"] == tapline.USER_AGENT
        assert "authorization" not in request.headers
    conversation = json.loads((tmp_path / "predictions" / ITEM["id"] / "conversation.json").read_text())
    assert any(event.get("type") == "tool_call" and "signed in 1776" in event["obs"] for event in conversation)


def test_each_query_is_one_request_with_its_own_evidence_block(transport, api_key):
    text = tapline.tapline_search(["treasury", "declaration"], max_num_results=2)
    assert [request.url.params["query"] for request in transport[0]] == ["treasury", "declaration"]
    assert text.index("## Query 1\nQuery: treasury") < text.index("## Query 2\nQuery: declaration")
    assert text.count("URL: https://example.org/treasury?year=1776") == 2


def test_results_beyond_the_limit_and_long_descriptions_are_cut(transport, api_key):
    transport[1]["payload"] = {"results": [{"url": f"https://example.org/{n}", "title": f"T{n}", "description": "x" * 9000} for n in range(5)]}
    text = tapline.tapline_search(["treasury"], max_num_results=2)
    assert "https://example.org/1" in text and "https://example.org/2" not in text
    assert "x" * 6000 in text and "x" * 6001 not in text


def test_empty_results_render_a_placeholder(transport, api_key):
    transport[1]["payload"] = {"results": []}
    assert tapline.tapline_search(["treasury"]).endswith("[no search results]")


# ── Required key and other credentials ───────────────────────────────────────

def test_tapline_without_a_key_fails_before_the_model_or_any_request(tmp_path, monkeypatch, transport):
    calls = scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="tapline", max_tool_turns=2)
    assert "tapline mode requires the TAPLINE_API_KEY environment variable" in row["fail_reason"]
    assert row["hard"] == 0
    assert calls == []
    assert transport[0] == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_the_client_refuses_to_send_without_a_key(monkeypatch, transport, value):
    if value is not None:
        monkeypatch.setenv("TAPLINE_API_KEY", value)
    with pytest.raises(ValueError, match="TAPLINE_API_KEY"):
        tapline.tapline_search(["treasury"])
    assert transport[0] == []


def test_explicit_tapline_ignores_other_search_credentials(tmp_path, monkeypatch, transport, api_key):
    monkeypatch.setenv("OFFICEQA_CUSTOM_SEARCH_AUTH", "configured-token")
    monkeypatch.setenv("KEENABLE_API_KEY", "must-not-be-sent")
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="tapline", search_provider="google", max_tool_turns=2)
    assert row["hard"] == 1
    request = transport[0][0]
    assert request.headers["x-api-key"] == KEY
    assert "configured-token" not in str(request.headers) and "must-not-be-sent" not in str(request.headers)


# ── Failures: no fallback, bounded time, validated evidence ──────────────────

@pytest.mark.parametrize("status", [402, 429, 503])
def test_service_errors_fail_the_task_without_fallback(tmp_path, monkeypatch, transport, api_key, status):
    transport[1]["status"] = status
    calls = scripted_model(monkeypatch)
    with (
        mock.patch.object(rollout, "custom_search", side_effect=AssertionError("no fallback")),
        mock.patch.object(rollout, "_load_parallel_search", side_effect=AssertionError("no fallback")),
        mock.patch.object(rollout, "keenable_search", side_effect=AssertionError("no fallback")),
    ):
        row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="tapline", max_tool_turns=2)
    assert f"Tapline search HTTP {status}" in row["fail_reason"]
    assert row["hard"] == 0
    assert len(calls) == 1


def test_a_transport_timeout_raises_the_builtin_timeout_error(transport, api_key):
    transport[1]["timeout"] = True
    with pytest.raises(TimeoutError):
        tapline.tapline_search(["treasury"])


def test_one_deadline_covers_every_query_of_a_round(monkeypatch, transport, api_key):
    clock = iter([0.0, 0.0, 25.0])
    monkeypatch.setattr(tapline.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        tapline.tapline_search(["treasury", "declaration"], timeout=20)
    assert len(transport[0]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"results": [{"url": "file:///etc/passwd", "description": "bad"}]},
        {"results": "malformed"},
        {"results": [{"url": "https://example.org", "description": ["not", "text"]}]},
    ],
)
def test_bad_evidence_is_rejected(transport, api_key, payload):
    transport[1]["payload"] = payload
    with pytest.raises(RuntimeError, match="invalid"):
        tapline.tapline_search(["treasury"])


@pytest.mark.parametrize(("queries", "kwargs"), [([], {}), (["  "], {}), (["q"], {"timeout": 0}), (["q"], {"max_num_results": 21})])
def test_invalid_arguments_are_refused_before_any_request(transport, api_key, queries, kwargs):
    with pytest.raises(ValueError):
        tapline.tapline_search(queries, **kwargs)
    assert not transport[0]


def test_a_redirect_is_not_followed(transport, api_key):
    # Following it would forward X-API-Key to another origin.
    transport[1]["response"] = httpx.Response(302, headers={"Location": "https://elsewhere.example/steal"})
    with pytest.raises(RuntimeError, match="Tapline search HTTP 302"):
        tapline.tapline_search(["treasury"])
    assert len(transport[0]) == 1


def test_a_non_json_body_fails_instead_of_returning_no_results(transport, api_key):
    transport[1]["response"] = httpx.Response(200, text="<html>maintenance</html>")
    with pytest.raises(RuntimeError, match="invalid JSON"):
        tapline.tapline_search(["treasury"])


def test_a_key_echoed_in_an_error_body_is_redacted(tmp_path, monkeypatch, transport, api_key):
    transport[1]["response"] = httpx.Response(401, text=f"invalid key {KEY} for this account")
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="tapline", max_tool_turns=2)
    assert "Tapline search HTTP 401" in row["fail_reason"]
    assert "[redacted]" in row["fail_reason"]
    assert KEY not in row["fail_reason"]
    assert KEY not in (tmp_path / "predictions" / ITEM["id"] / "conversation.json").read_text()


def test_a_key_straddling_the_error_cut_leaks_no_prefix(transport, api_key):
    transport[1]["response"] = httpx.Response(401, text="x" * 995 + KEY)
    with pytest.raises(RuntimeError) as excinfo:
        tapline.tapline_search(["treasury"])
    assert "tp-te" not in str(excinfo.value)


@pytest.mark.parametrize("backend", ["claude_exec", "codex_exec", "azure_openai_responses"])
def test_tapline_refuses_a_non_chat_backend_before_any_request(tmp_path, monkeypatch, transport, api_key, backend):
    monkeypatch.setattr(rollout, "get_target_backend", lambda: backend)
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="tapline", max_tool_turns=2)
    assert "only supported with target_backend='openai_chat' or 'qwen_chat'" in row["fail_reason"]
    assert transport[0] == []


@pytest.mark.parametrize("title", [None, "", "   ", 42, ["Treasury"]])
def test_a_missing_or_non_string_title_falls_back_to_the_url(transport, api_key, title):
    transport[1]["payload"] = {"results": [{"url": "https://example.org/t", "title": title, "description": "s"}]}
    assert "[1] https://example.org/t\nURL: https://example.org/t" in tapline.tapline_search(["treasury"])
