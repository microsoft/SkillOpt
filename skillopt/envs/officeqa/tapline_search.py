"""Tapline web search client for the OfficeQA controller's search rounds.

Reached only through the explicit `search_mode=tapline` selection, and only
with `TAPLINE_API_KEY` set. Every call sends each of the model's generated
queries, and nothing else from the task, to Tapline's Brave web search endpoint.
"""
from __future__ import annotations

import os
import time
from urllib.parse import urlsplit

import httpx

from skillopt import __version__

SEARCH_URL = "https://api.tapline.sh/v1/brave-search/search"
API_KEY_ENV = "TAPLINE_API_KEY"
USER_AGENT = f"SkillOpt/{__version__} (+https://github.com/microsoft/SkillOpt)"
# One Brave results page holds 20 web results.
MAX_RESULTS_LIMIT = 20


def _render(index: int, query: str, results: list, max_num_results: int) -> str:
    blocks = []
    for item in results[:max_num_results]:
        if not isinstance(item, dict):
            raise RuntimeError("Tapline search returned an invalid result item")
        url = item.get("url")
        description = item.get("description") or ""
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).netloc:
            raise RuntimeError("Tapline search returned an invalid result URL")
        if not isinstance(description, str):
            raise RuntimeError("Tapline search returned an invalid description")
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            title = url
        blocks.append(f"[{len(blocks) + 1}] {title.strip()}\nURL: {url}\n{description.strip()[:6000]}")
    body = "\n\n".join(blocks) if blocks else "[no search results]"
    return f"## Query {index}\nQuery: {query}\n\n{body}"


def tapline_search(queries: list[str], *, max_num_results: int = 4, timeout: float = 20) -> str:
    """Search each query within one round deadline and render URL evidence.

    Requires `TAPLINE_API_KEY`. Service errors propagate to the controller; an
    exceeded deadline always raises the built-in `TimeoutError`.
    """
    if not queries or any(not isinstance(query, str) or not query.strip() for query in queries):
        raise ValueError("Tapline search requires non-empty queries")
    if timeout <= 0 or not 1 <= max_num_results <= MAX_RESULTS_LIMIT:
        raise ValueError(f"Tapline search needs a positive timeout and 1-{MAX_RESULTS_LIMIT} results")
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise ValueError(f"tapline mode requires the {API_KEY_ENV} environment variable")
    headers = {"User-Agent": USER_AGENT, "X-API-Key": api_key}
    deadline = time.monotonic() + timeout
    sections = []
    with httpx.Client(headers=headers, follow_redirects=False) as client:
        for index, query in enumerate(queries, start=1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Tapline search exceeded its {timeout}s deadline")
            try:
                response = client.get(SEARCH_URL, params={"query": query}, timeout=remaining)
            except httpx.TimeoutException as exc:
                raise TimeoutError(f"Tapline search exceeded its {timeout}s deadline") from exc
            # httpx applies `timeout` per phase, so a slow response can still end past the round deadline.
            if time.monotonic() > deadline:
                raise TimeoutError(f"Tapline search exceeded its {timeout}s deadline")
            if response.status_code != 200:
                # Redact before cutting: the text reaches fail_reason, results.jsonl and the reflection prompt.
                detail = response.text.replace(api_key, "[redacted]")
                raise RuntimeError(f"Tapline search HTTP {response.status_code}: {detail[:1000]}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError("Tapline search returned invalid JSON") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise RuntimeError("Tapline search returned invalid results")
            sections.append(_render(index, query, payload["results"], max_num_results))
    return "\n\n".join(sections)
