"""Regression tests for stray end markers in optimizer protected regions."""
from __future__ import annotations

import unittest

from skillopt.optimizer.appendix import (
    APPENDIX_END,
    APPENDIX_HEADING,
    APPENDIX_START,
    append_to_appendix_field,
    extract_appendix_notes,
    has_appendix_field,
)
from skillopt.optimizer.skill import _is_in_protected_region, apply_patch_with_report
from skillopt.optimizer.slow_update import (
    SLOW_UPDATE_END,
    SLOW_UPDATE_START,
    extract_slow_update_field,
    has_slow_update_field,
    replace_slow_update_field,
)


class TestProtectedRegionMarkerOrdering(unittest.TestCase):
    def test_appendix_stray_end_marker_before_start_does_not_drop_notes(self):
        skill = (
            f"# Skill\n\nstray {APPENDIX_END} before block\n\n"
            f"{APPENDIX_START}\n{APPENDIX_HEADING}\n- Note A\n{APPENDIX_END}\n"
        )
        self.assertTrue(has_appendix_field(skill))
        self.assertEqual(extract_appendix_notes(skill), ["Note A"])

        updated = append_to_appendix_field(skill, ["Note B"])
        self.assertEqual(extract_appendix_notes(updated), ["Note A", "Note B"])

    def test_appendix_end_only_without_start_reports_false_and_empty(self):
        skill = f"# Skill\n{APPENDIX_END}\n"
        self.assertFalse(has_appendix_field(skill))
        self.assertEqual(extract_appendix_notes(skill), [])

    def test_slow_update_stray_end_marker_before_start_preserves_content(self):
        skill = (
            f"# Skill\n\nstray {SLOW_UPDATE_END} before block\n\n"
            f"{SLOW_UPDATE_START}\nStrategic rule 1\n{SLOW_UPDATE_END}\n"
        )
        self.assertTrue(has_slow_update_field(skill))
        self.assertEqual(extract_slow_update_field(skill), "Strategic rule 1")

        replaced = replace_slow_update_field(skill, "Strategic rule 2")
        self.assertEqual(extract_slow_update_field(replaced), "Strategic rule 2")

    def test_slow_update_end_before_start_not_treated_as_valid_field(self):
        skill = f"# Skill\n{SLOW_UPDATE_END}\n{SLOW_UPDATE_START}\nunclosed\n"
        self.assertFalse(has_slow_update_field(skill))
        self.assertEqual(extract_slow_update_field(skill), "")

    def test_protected_region_guard_survives_stray_end_marker(self):
        skill = (
            f"# Skill\n\nstray {SLOW_UPDATE_END} and {APPENDIX_END}\n\n"
            f"{SLOW_UPDATE_START}\nProtected guidance\n{SLOW_UPDATE_END}\n\n"
            f"{APPENDIX_START}\n## Execution Notes\n- Protected note\n{APPENDIX_END}\n"
        )
        self.assertTrue(_is_in_protected_region(skill, "Protected guidance"))
        self.assertTrue(_is_in_protected_region(skill, "Protected note"))

        patched, report = apply_patch_with_report(
            skill,
            {
                "edits": [
                    {
                        "op": "replace",
                        "target": "Protected guidance",
                        "content": "Tampered",
                    },
                    {
                        "op": "delete",
                        "target": "Protected note",
                    },
                ]
            },
        )
        self.assertIn("Protected guidance", patched)
        self.assertIn("Protected note", patched)
        self.assertNotIn("Tampered", patched)
        self.assertTrue(all(r["status"].startswith("skipped") for r in report))


if __name__ == "__main__":
    unittest.main()
