"""Appendix notes must survive a rewrite when the skill holds more than one block.

``append_to_appendix_field`` removes every appendix block and writes one merged
block back. Before the fix, ``extract_appendix_notes`` read only the first
START/END pair, so the notes in any later block were dropped on the next append.
"""

from __future__ import annotations

import pytest

from skillopt.optimizer.appendix import (
    APPENDIX_END,
    APPENDIX_HEADING,
    APPENDIX_START,
    append_to_appendix_field,
    extract_appendix_notes,
)


def _block(*notes: str) -> str:
    lines = [APPENDIX_START, APPENDIX_HEADING]
    lines += [f"- {note}" for note in notes]
    lines.append(APPENDIX_END)
    return "\n".join(lines)


def _two_block_skill(first: list[str], second: list[str]) -> str:
    return f"# Skill\n\nBody text.\n\n{_block(*first)}\n\nMore body.\n\n{_block(*second)}\n"


def test_extract_reads_notes_from_every_block():
    skill = _two_block_skill(["note A"], ["note B"])
    assert extract_appendix_notes(skill) == ["note A", "note B"]


def test_extract_single_block_is_unchanged():
    skill = f"Body.\n\n{_block('only note')}\n"
    assert extract_appendix_notes(skill) == ["only note"]


@pytest.mark.parametrize(
    "skill",
    [
        "No appendix here.",
        f"Body.\n{APPENDIX_START}\n{APPENDIX_HEADING}\n- open but never closed",
        f"Body.\n{APPENDIX_END}\n",
    ],
)
def test_extract_returns_empty_for_missing_or_unclosed_block(skill):
    assert extract_appendix_notes(skill) == []


def test_append_keeps_notes_from_second_block():
    skill = _two_block_skill(["note A"], ["note B"])
    updated = append_to_appendix_field(skill, ["note C"])
    assert extract_appendix_notes(updated) == ["note A", "note B", "note C"]


def test_append_keeps_second_block_text_in_the_rewritten_skill():
    skill = _two_block_skill(["note A"], ["note B"])
    updated = append_to_appendix_field(skill, ["note C"])
    assert "note B" in updated
    assert updated.count(APPENDIX_START) == 1


def test_append_still_dedupes_notes_across_blocks():
    skill = _two_block_skill(["shared note"], ["shared note", "other note"])
    updated = append_to_appendix_field(skill, ["other note"])
    assert extract_appendix_notes(updated) == ["shared note", "other note"]


def test_append_to_single_block_is_unchanged():
    skill = f"Body.\n\n{_block('note A')}\n"
    updated = append_to_appendix_field(skill, ["note B"])
    assert extract_appendix_notes(updated) == ["note A", "note B"]
    assert updated.count(APPENDIX_START) == 1
