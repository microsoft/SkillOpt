"""Slow-update guidance must not be able to close the protected region early."""

from skillopt.optimizer.slow_update import (
    SLOW_UPDATE_END,
    extract_slow_update_field,
    replace_slow_update_field,
)

BASE = "# Skill\n\nBody text.\n"


def test_end_marker_in_guidance_does_not_leave_text_outside_the_region():
    guidance = "Rule A\n" + SLOW_UPDATE_END + "\nRule B"

    skill = replace_slow_update_field(BASE, guidance)

    assert "Rule B" not in skill.split(SLOW_UPDATE_END)[-1]
    assert extract_slow_update_field(skill) == "Rule A\n\nRule B"


def test_guidance_without_markers_is_stored_as_written():
    skill = replace_slow_update_field(BASE, "Check units before answering.")

    assert extract_slow_update_field(skill) == "Check units before answering."
    assert skill.count(SLOW_UPDATE_END) == 1
