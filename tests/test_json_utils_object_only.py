"""extract_json returns a JSON object or None, as its return type says.

A ```json fence whose content is a valid JSON array or string used to be
returned as is. Callers then read it as an object: reflect.py checks
``"patch" in result`` and assigns ``result["source_type"]``, which raises
TypeError for a string. A fenced array is also not an object, so the bare
``{...}`` search must not pull one object out of it.
"""

from __future__ import annotations

import pytest

from skillopt.utils.json_utils import extract_json


@pytest.mark.parametrize(
    "text",
    [
        '```json\n[{"op": "add", "text": "use a table"}]\n```',
        '```json\n["a", "b"]\n```',
        '```json\n"just a string"\n```',
        "```json\n42\n```",
    ],
)
def test_fenced_non_object_json_is_not_returned(text):
    assert extract_json(text) is None


def test_fenced_array_does_not_yield_an_object_from_inside_it():
    text = '```json\n[{"op": "delete", "target": "old rule"}]\n```'

    assert extract_json(text) is None


def test_fenced_object_is_returned():
    assert extract_json('```json\n{"edits": [{"op": "add"}]}\n```') == {"edits": [{"op": "add"}]}


def test_bare_object_after_prose_is_returned():
    assert extract_json('Here is the patch: {"patch": {"edits": []}} done') == {"patch": {"edits": []}}


def test_plain_text_still_returns_none():
    assert extract_json("No JSON in this reply.") is None
