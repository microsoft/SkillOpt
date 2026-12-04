"""OfficeQA `search_mode=specstream` selection, request data boundary and evidence handling."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest

from skillopt.envs.officeqa import rollout
from skillopt.envs.officeqa import specstream_search as specstream
from skillopt.envs.officeqa.adapter import OfficeQAAdapter

KEY = "ss-test-key"
ITEM = {"id": "treasury", "question": "When was the declaration signed?", "ground_truth": "1776"}
PAYLOAD = {
    "data": {
        "request_id": "req_1",
        "query": "declaration treasury history",
        "took_ms": 300,
        "price_usd": 0.001,
        "sources": [
            {
                "url": "https://example.org/treasury?year=1776",
                "title": "Treasury history",
                "snippet": "The declaration was signed in 1776.",
                "site": "example.org",
                "published": "2026-11-30",
                "highlights": [],
                "excerpt": None,
            }
        ],
    }
}


@pytest.fixture(autouse=True)
def isolated_search_config(monkeypatch):
    for name in ("OFFICEQA_CUSTOM_SEARCH_AUTH", "OFFICEQA_SEARCH_API_URL", "PARALLEL_API_KEY", "KEENABLE_API_KEY", "SPECSTREAM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rollout, "get_target_backend", lambda: "openai_chat")


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("SPECSTREAM_API_KEY", KEY)
    return KEY


@pytest.fixture
def transport(monkeypatch):
    """Record the HTTP requests the client sends and answer them from `behavior`."""
    requests = []
    behavior = {"payload": PAYLOAD, "status": 200, "timeout": False, "response": None}
    original_client = httpx.Client

    def handler(request):
        requests.append((request, json.loads(request.content)))
        if behavior["response"] is not None:
            return behavior["response"]
        if behavior["timeout"]:
            raise httpx.ReadTimeout("read timed out", request=request)
        if behavior["status"] != 200:
            return httpx.Response(behavior["status"], json={"error": {"code": "rate_limited", "message": "Too many requests"}})
        return httpx.Response(200, json=behavior["payload"])

    def client(**kwargs):
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(specstream.httpx, "Client", client)
    return requests, behavior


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


# ── Selection: SpecStream is never automatic ─────────────────────────────────

@pytest.mark.parametrize("mode", ["auto", "", None, "web", "specstream_search", "keenable", "parallel"])
def test_auto_and_other_modes_never_select_specstream(mode):
    assert rollout._normalize_search_mode(mode) != rollout._SPECSTREAM_SEARCH_MODE


@pytest.mark.parametrize("mode", ["specstream", "SPECSTREAM", " SpecStream "])
def test_specstream_requires_explicit_selection(mode):
    assert rollout._normalize_search_mode(mode) == rollout._SPECSTREAM_SEARCH_MODE


@pytest.mark.parametrize("mode", ["auto", "offline"])
def test_fresh_config_never_calls_specstream(tmp_path, monkeypatch, transport, api_key, mode):
    docs = tmp_path / "docs"
    docs.mkdir()
    # A key is set and the model asks for search; outside explicit specstream mode nothing may reach SpecStream.
    responses = iter(['<search_queries>["declaration treasury history"]</search_queries>'])
    monkeypatch.setattr(
        rollout, "chat_target_messages",
        lambda **kwargs: (SimpleNamespace(content=next(responses, "<answer>1776</answer>")), {}),
    )
    rollout.process_one(ITEM, str(tmp_path / "out"), "", search_mode=mode, use_local_tools=False, data_dirs=[str(docs)])
    assert transport[0] == []


# ── Rollout through the search endpoint ──────────────────────────────────────

@pytest.mark.parametrize("backend", ["openai_chat", "qwen_chat"])
def test_explicit_specstream_searches_and_consumes_evidence(tmp_path, monkeypatch, transport, api_key, backend):
    monkeypatch.setattr(rollout, "get_target_backend", lambda: backend)
    calls = scripted_model(monkeypatch, rounds=2)
    adapter = OfficeQAAdapter(search_mode="specstream", workers=1, max_tool_turns=3)
    rows = adapter.rollout([ITEM], "Read evidence before answering.", str(tmp_path))
    assert rows[0]["predicted_answer"] == "1776"
    assert rows[0]["hard"] == 1
    assert len(calls) == 3
    requests, _ = transport
    assert len(requests) == 2
    for request, body in requests:
        assert request.method == "POST"
        assert str(request.url) == specstream.SEARCH_URL
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert request.headers["user-agent"] == specstream.USER_AGENT
        assert "x-api-key" not in request.headers
        # Documented data boundary: only the generated query leaves, never the task question.
        assert body == {"q": "declaration treasury history", "num": 4, "speed": "fast"}
        assert ITEM["question"] not in request.content.decode()
    conversation = json.loads((tmp_path / "predictions" / ITEM["id"] / "conversation.json").read_text())
    assert any(event.get("type") == "tool_call" and "signed in 1776" in event["obs"] for event in conversation)


def test_the_data_envelope_is_parsed_into_evidence(transport, api_key):
    text = specstream.specstream_search(["treasury"])
    assert text == (
        "## Query 1\nQuery: treasury\n\n"
        "[1] Treasury history\nURL: https://example.org/treasury?year=1776\n"
        "Published: 2026-11-30\nThe declaration was signed in 1776."
    )


def test_sources_outside_the_data_envelope_are_rejected(transport, api_key):
    transport[1]["payload"] = PAYLOAD["data"]
    with pytest.raises(RuntimeError, match="invalid results"):
        specstream.specstream_search(["treasury"])


def test_each_query_is_one_request_with_its_own_evidence_block(transport, api_key):
    text = specstream.specstream_search(["treasury", "declaration"], max_num_results=2)
    assert [body["q"] for _, body in transport[0]] == ["treasury", "declaration"]
    assert all(body["num"] == 2 and body["speed"] == "fast" for _, body in transport[0])
    assert text.index("## Query 1\nQuery: treasury") < text.index("## Query 2\nQuery: declaration")
    assert text.count("URL: https://example.org/treasury?year=1776") == 2


def test_results_beyond_the_limit_and_long_snippets_are_cut(transport, api_key):
    transport[1]["payload"] = {"data": {"sources": [{"url": f"https://example.org/{n}", "title": f"T{n}", "snippet": "x" * 9000} for n in range(5)]}}
    text = specstream.specstream_search(["treasury"], max_num_results=2)
    assert "https://example.org/1" in text and "https://example.org/2" not in text
    assert "x" * 6000 in text and "x" * 6001 not in text


def test_sources_without_a_url_are_skipped(transport, api_key):
    transport[1]["payload"] = {"data": {"sources": [
        {"title": "no url", "snippet": "skip me"},
        {"url": "", "title": "empty url", "snippet": "skip me too"},
        {"url": "https://example.org/kept", "title": "Kept", "snippet": "kept"},
    ]}}
    text = specstream.specstream_search(["treasury"], max_num_results=1)
    assert "skip me" not in text
    assert "[1] Kept\nURL: https://example.org/kept\nkept" in text


def test_highlights_fill_in_for_an_empty_snippet(transport, api_key):
    transport[1]["payload"] = {"data": {"sources": [
        {"url": "https://example.org/h", "title": "H", "snippet": "", "published": None, "highlights": ["Signed in 1776.", "At the Treasury."]},
    ]}}
    text = specstream.specstream_search(["treasury"])
    assert "[1] H\nURL: https://example.org/h\nSigned in 1776. At the Treasury." in text
    assert "Published:" not in text


def test_empty_results_render_a_placeholder(transport, api_key):
    transport[1]["payload"] = {"data": {"sources": []}}
    assert specstream.specstream_search(["treasury"]).endswith("[no search results]")


# ── Required key and other credentials ───────────────────────────────────────

def test_the_client_refuses_to_run_without_a_key(transport):
    with pytest.raises(ValueError, match="SPECSTREAM_API_KEY"):
        specstream.specstream_search(["treasury"])
    assert transport[0] == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_a_missing_key_fails_before_the_first_model_call(tmp_path, monkeypatch, transport, value):
    if value is not None:
        monkeypatch.setenv("SPECSTREAM_API_KEY", value)
    calls = scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="specstream", max_tool_turns=2)
    assert "specstream mode requires the SPECSTREAM_API_KEY environment variable" in row["fail_reason"]
    assert row["hard"] == 0
    assert calls == []
    assert transport[0] == []


def test_explicit_specstream_ignores_other_search_credentials(tmp_path, monkeypatch, transport, api_key):
    monkeypatch.setenv("OFFICEQA_CUSTOM_SEARCH_AUTH", "configured-token")
    monkeypatch.setenv("PARALLEL_API_KEY", "must-not-be-sent")
    monkeypatch.setenv("KEENABLE_API_KEY", "must-not-be-sent-either")
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="specstream", search_provider="google", max_tool_turns=2)
    assert row["hard"] == 1
    request, _ = transport[0][0]
    assert str(request.url) == specstream.SEARCH_URL
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert "x-api-key" not in request.headers
    assert "configured-token" not in str(request.headers) and "must-not-be-sent" not in str(request.headers)


# ── Failures: no fallback, bounded time, validated evidence ──────────────────

@pytest.mark.parametrize("status", [401, 402, 429, 503])
def test_service_errors_fail_the_task_without_fallback(tmp_path, monkeypatch, transport, api_key, status):
    transport[1]["status"] = status
    calls = scripted_model(monkeypatch)
    with (
        mock.patch.object(rollout, "custom_search", side_effect=AssertionError("no fallback")),
        mock.patch.object(rollout, "_load_parallel_search", side_effect=AssertionError("no fallback")),
        mock.patch.object(rollout, "keenable_search", side_effect=AssertionError("no fallback")),
    ):
        row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="specstream", max_tool_turns=2)
    assert f"SpecStream search HTTP {status}: Too many requests" in row["fail_reason"]
    assert row["hard"] == 0
    assert len(calls) == 1


def test_an_error_without_a_message_falls_back_to_the_body(transport, api_key):
    transport[1]["response"] = httpx.Response(502, text="Bad Gateway")
    with pytest.raises(RuntimeError, match="SpecStream search HTTP 502: Bad Gateway"):
        specstream.specstream_search(["treasury"])


def test_a_transport_timeout_raises_the_builtin_timeout_error(transport, api_key):
    transport[1]["timeout"] = True
    with pytest.raises(TimeoutError):
        specstream.specstream_search(["treasury"])


def test_one_deadline_covers_every_query_of_a_round(monkeypatch, transport, api_key):
    clock = iter([0.0, 0.0, 10.0, 25.0])
    monkeypatch.setattr(specstream.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        specstream.specstream_search(["treasury", "declaration"], timeout=20)
    assert len(transport[0]) == 1


def test_a_response_that_ends_past_the_deadline_fails_the_round(monkeypatch, transport, api_key):
    # One query: checked before the request at t=0, the response lands at t=25.
    clock = iter([0.0, 0.0, 25.0])
    monkeypatch.setattr(specstream.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        specstream.specstream_search(["treasury"], timeout=20)
    assert len(transport[0]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"data": {"sources": [{"url": "file:///etc/passwd", "snippet": "bad"}]}},
        {"data": {"sources": "malformed"}},
        {"data": {"sources": [{"url": "https://example.org", "snippet": ["not", "text"]}]}},
        {"data": {"sources": ["not a dict"]}},
        {"data": None},
        [],
    ],
)
def test_bad_evidence_is_rejected(transport, api_key, payload):
    transport[1]["payload"] = payload
    with pytest.raises(RuntimeError, match="invalid"):
        specstream.specstream_search(["treasury"])


@pytest.mark.parametrize(("queries", "kwargs"), [([], {}), (["  "], {}), (["q"], {"timeout": 0}), (["q"], {"max_num_results": 0}), (["q"], {"max_num_results": 51})])
def test_invalid_arguments_are_refused_before_any_request(transport, api_key, queries, kwargs):
    with pytest.raises(ValueError):
        specstream.specstream_search(queries, **kwargs)
    assert not transport[0]


def test_a_redirect_is_not_followed(transport, api_key):
    # Following a 307 would resend the query to another origin, and the bearer key with it on a same-origin target.
    transport[1]["response"] = httpx.Response(307, headers={"Location": "https://elsewhere.example/steal"})
    with pytest.raises(RuntimeError, match="SpecStream search HTTP 307"):
        specstream.specstream_search(["treasury"])
    assert [str(request.url) for request, _ in transport[0]] == [specstream.SEARCH_URL]


def test_a_non_json_body_fails_instead_of_returning_no_results(transport, api_key):
    transport[1]["response"] = httpx.Response(200, text="<html>maintenance</html>")
    with pytest.raises(RuntimeError, match="invalid JSON"):
        specstream.specstream_search(["treasury"])


def test_a_key_echoed_in_an_error_message_is_redacted(tmp_path, monkeypatch, transport, api_key):
    transport[1]["response"] = httpx.Response(401, json={"error": {"code": "unauthorized", "message": f"invalid key {KEY} for this workspace"}})
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="specstream", max_tool_turns=2)
    assert "SpecStream search HTTP 401: invalid key [redacted] for this workspace" in row["fail_reason"]
    assert KEY not in row["fail_reason"]
    assert KEY not in (tmp_path / "predictions" / ITEM["id"] / "conversation.json").read_text()


def test_a_key_echoed_in_a_plain_error_body_is_redacted(transport, api_key):
    transport[1]["response"] = httpx.Response(401, text=f"bad bearer {KEY}")
    with pytest.raises(RuntimeError) as excinfo:
        specstream.specstream_search(["treasury"])
    assert "[redacted]" in str(excinfo.value) and KEY not in str(excinfo.value)


def test_a_key_straddling_the_error_cut_leaks_no_prefix(transport, api_key):
    transport[1]["response"] = httpx.Response(401, text="x" * 995 + KEY)
    with pytest.raises(RuntimeError) as excinfo:
        specstream.specstream_search(["treasury"])
    assert KEY[:5] not in str(excinfo.value)


@pytest.mark.parametrize("backend", ["codex_exec", "copilot_exec", "azure_openai_responses"])
def test_specstream_refuses_a_non_chat_backend_before_any_request(tmp_path, monkeypatch, transport, api_key, backend):
    monkeypatch.setattr(rollout, "get_target_backend", lambda: backend)
    scripted_model(monkeypatch)
    row = rollout.process_one(ITEM, str(tmp_path), "", search_mode="specstream", max_tool_turns=2)
    assert "only supported with target_backend='openai_chat' or 'qwen_chat'" in row["fail_reason"]
    assert transport[0] == []


@pytest.mark.parametrize("title", [None, "", "   ", 42, ["Treasury"]])
def test_a_missing_or_non_string_title_falls_back_to_the_url(transport, api_key, title):
    transport[1]["payload"] = {"data": {"sources": [{"url": "https://example.org/t", "title": title, "snippet": "s"}]}}
    assert "[1] https://example.org/t\nURL: https://example.org/t" in specstream.specstream_search(["treasury"])
