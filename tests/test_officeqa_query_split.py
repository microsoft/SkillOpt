"""A query containing a comma is kept whole when the model wrote it as JSON.

``_extract_search_queries`` split a single query at commas and semicolons even
when the reply was a JSON list or dict, so a document name such as
``Treasury Bulletin, 1941`` became two searches. The split now applies only to
a plain-text reply that is not JSON.
"""

from __future__ import annotations

import pytest

from skillopt.envs.officeqa.rollout import _extract_search_queries


def _queries(body):
    return _extract_search_queries(f"<search_queries>{body}</search_queries>")


@pytest.mark.parametrize(
    "body",
    [
        '["Treasury Bulletin, 1941"]',
        '{"queries": ["Treasury Bulletin, 1941"]}',
        '{"query": "Treasury Bulletin, 1941"}',
        '"Treasury Bulletin, 1941"',
    ],
)
def test_json_query_with_comma_is_kept_whole(body):
    assert _queries(body) == ["Treasury Bulletin, 1941"]


def test_json_list_of_queries_is_kept_as_written():
    assert _queries('["revenue, 2019", "net income"]') == ["revenue, 2019", "net income"]


def test_plain_text_query_with_comma_is_still_split():
    assert _queries("Treasury Bulletin, 1941") == ["Treasury Bulletin", "1941"]


def test_plain_text_semicolon_list_is_still_split():
    assert _queries("federal debt; treasury bonds") == ["federal debt", "treasury bonds"]


def test_plain_text_query_without_separator_is_unchanged():
    assert _queries("Treasury Bulletin 1941") == ["Treasury Bulletin 1941"]
