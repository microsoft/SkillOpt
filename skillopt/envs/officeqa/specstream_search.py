"""SpecStream web search client for the OfficeQA controller's search rounds.

Reached only through the explicit `search_mode=specstream` selection, and only
with `SPECSTREAM_API_KEY` set. Every call sends each of the model's generated
queries, and nothing else from the task, to SpecStream's web search API.
"""
from __future__ import annotations

import os
import time
from urllib.parse import urlsplit

import httpx

from skillopt import __version__

SEARCH_URL = "https://api.specstream.ai/v1/web-search"
API_KEY_ENV = "SPECSTREAM_API_KEY"
USER_AGENT = f"SkillOpt/{__version__} (+https://github.com/microsoft/SkillOpt)"
# `fast` is the lower-cost search tier.
SPEED = "fast"
MAX_RESULTS_LIMIT = 50


def _render(index: int, query: str, sources: list, max_num_results: int) -> str:
    blocks = []
    for item in sources:
        if len(blocks) >= max_num_results:
            break
        if not isinstance(item, dict):
            raise RuntimeError("SpecStream search returned an invalid source item")
        url = item.get("url")
        if url is None or url == "":
            continue
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).netloc:
            raise RuntimeError("SpecStream search returned an invalid source URL")
        snippet = item.get("snippet") or ""
        if not isinstance(snippet, str):
            raise RuntimeError("SpecStream search returned an invalid snippet")
        if not snippet.strip():
            highlights = item.get("highlights") or []
            if not isinstance(highlights, list):
                raise RuntimeError("SpecStream search returned invalid highlights")
            snippet = " ".join(text.strip() for text in highlights if isinstance(text, str) and text.strip())
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            title = url
        published = item.get("published")
        dated = f"Published: {published.strip()}\n" if isinstance(published, str) and published.strip() else ""
        blocks.append(f"[{len(blocks) + 1}] {title.strip()}\nURL: {url}\n{dated}{snippet.strip()[:6000]}")
    body = "\n\n".join(blocks) if blocks else "[no search results]"
    return f"## Query {index}\nQuery: {query}\n\n{body}"


def _error_detail(response: httpx.Response) -> str:
    """Prefer the API's `error.message`; fall back to the raw body text."""
    try:
        payload = response.json()
    except ValueError:
        return response.text
    error = payload.get("error") if isinstance(payload, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) and message.strip() else response.text


def specstream_search(queries: list[str], *, max_num_results: int = 4, timeout: float = 20) -> str:
    """Search each query within one round deadline and render URL evidence.

    Requires `SPECSTREAM_API_KEY`. Service errors propagate to the controller;
    an exceeded deadline always raises the built-in `TimeoutError`.
    """
    if not queries or any(not isinstance(query, str) or not query.strip() for query in queries):
        raise ValueError("SpecStream search requires non-empty queries")
    if timeout <= 0 or not 1 <= max_num_results <= MAX_RESULTS_LIMIT:
        raise ValueError(f"SpecStream search needs a positive timeout and 1-{MAX_RESULTS_LIMIT} results")
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise ValueError(f"specstream mode requires the {API_KEY_ENV} environment variable")
    headers = {"User-Agent": USER_AGENT, "Authorization": f"Bearer {api_key}"}
    deadline = time.monotonic() + timeout
    sections = []
    # Redirects are not followed, so the key and the queries only ever go to SEARCH_URL.
    with httpx.Client(headers=headers, follow_redirects=False) as client:
        for index, query in enumerate(queries, start=1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"SpecStream search exceeded its {timeout}s deadline")
            try:
                response = client.post(
                    SEARCH_URL, json={"q": query, "num": max_num_results, "speed": SPEED}, timeout=remaining,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError(f"SpecStream search exceeded its {timeout}s deadline") from exc
            # httpx applies `timeout` per phase, so a slow response can still end
            # past the round deadline; check it again once the response is in.
            if time.monotonic() > deadline:
                raise TimeoutError(f"SpecStream search exceeded its {timeout}s deadline")
            if response.status_code != 200:
                # The error text reaches fail_reason, results.jsonl and the
                # reflection prompt. Redact before cutting, so a key straddling
                # the cut can't leak a prefix.
                detail = _error_detail(response).replace(api_key, "[redacted]")
                raise RuntimeError(f"SpecStream search HTTP {response.status_code}: {detail[:1000]}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError("SpecStream search returned invalid JSON") from exc
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
                raise RuntimeError("SpecStream search returned invalid results")
            sections.append(_render(index, query, data["sources"], max_num_results))
    return "\n\n".join(sections)
