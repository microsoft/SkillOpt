"""Tests for paraphrase deduplication and consolidation fallback in skill-aware appendix."""
from __future__ import annotations

import unittest

from skillopt.optimizer.appendix import append_to_appendix_field, extract_appendix_notes
from skillopt.optimizer.skill_aware import consolidate_appendix_notes


class TestAppendixParaphraseDedup(unittest.TestCase):
    def test_reordered_paraphrase_notes_are_deduplicated(self):
        skill = "# Skill\n"
        notes = [
            "Always call apis.supervisor.complete_task with answer before ending the episode.",
            "Before ending the episode, always call apis.supervisor.complete_task with answer.",
            "Verify every file path exists before reading it from disk.",
        ]
        updated = append_to_appendix_field(skill, notes)
        extracted = extract_appendix_notes(updated)
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted[0], notes[0])
        self.assertEqual(extracted[1], notes[2])

    def test_opposite_polarity_notes_are_preserved(self):
        skill = "# Skill\n"
        notes = [
            "Always include transaction IDs and counts in the final answer.",
            "Never include transaction IDs and counts in the final answer.",
        ]
        updated = append_to_appendix_field(skill, notes)
        self.assertEqual(extract_appendix_notes(updated), notes)

    def test_distinct_short_notes_are_not_merged(self):
        skill = "# Skill\n"
        notes = [
            "Return JSON output only.",
            "Return YAML output only.",
        ]
        updated = append_to_appendix_field(skill, notes)
        self.assertEqual(extract_appendix_notes(updated), notes)

    def test_consolidate_appendix_notes_falls_back_to_deterministic_dedup_on_llm_error(self):
        notes = [
            "Always call complete_task with answer before ending the episode.",
            "Before ending the episode, always call complete_task with answer!",
            "Check date ranges carefully before aggregating quarterly totals.",
        ]

        def failing_chat(**_kwargs):
            raise RuntimeError("transient error")

        compacted = consolidate_appendix_notes(notes, chat_fn=failing_chat)
        self.assertEqual(len(compacted), 2)
        self.assertEqual(compacted[0], notes[0])
        self.assertEqual(compacted[1], notes[2])


if __name__ == "__main__":
    unittest.main()
