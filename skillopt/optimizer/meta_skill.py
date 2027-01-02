"""Optimizer-side meta skill memory for cross-epoch optimization guidance.

This module maintains a compact optimizer-facing memory distilled from
adjacent-epoch skill comparisons. Unlike ``slow_update``, it does not
modify the target skill document. Instead, it produces guidance meant to
improve future optimizer behavior when proposing, merging, and ranking edits.
"""
from __future__ import annotations

import traceback

from skillopt.model import chat_optimizer
from skillopt.optimizer.slow_update import content_text, format_comparison_text
from skillopt.prompts import load_prompt
from skillopt.utils import extract_json


def format_meta_skill_context(meta_skill_content: str) -> str:
    """Render optimizer memory into a prompt-ready context block."""
    content = (meta_skill_content or "").strip()
    if not content:
        return ""
    return (
        "## Optimizer Meta Skill\n"
        "This is optimizer-side memory distilled from prior epoch transitions in "
        "this environment. Use it to improve how you propose, merge, and rank "
        "skill edits. Prefer it when the current evidence is ambiguous, but do "
        "not force it if the current trajectories clearly contradict it.\n\n"
        f"{content}"
    )


def run_meta_skill(
    prev_skill: str,
    curr_skill: str,
    comparison_pairs: list[dict],
    *,
    prev_meta_skill_content: str = "",
    system_prompt: str | None = None,
    traj_char_budget: int = 0,
    parse_retries: int = 0,
) -> dict | None:
    """Produce updated optimizer-side meta skill from adjacent epochs.

    ``traj_char_budget`` and ``parse_retries`` behave as in ``run_slow_update``.
    """
    actual_system = system_prompt if system_prompt is not None else load_prompt("meta_skill")

    prev_meta_section = (
        prev_meta_skill_content.strip()
        if prev_meta_skill_content and prev_meta_skill_content.strip()
        else "(No previous optimizer meta skill — this is the first update.)"
    )

    comparison_text = format_comparison_text(comparison_pairs, traj_char_budget=traj_char_budget)
    user = (
        f"## Previous Epoch Last-Step Skill\n{prev_skill}\n\n"
        f"## Current Epoch Last-Step Skill\n{curr_skill}\n\n"
        f"## Previous Optimizer Meta Skill\n"
        f"The following optimizer memory was available during the current epoch. "
        f"Reflect on whether it improved or harmed the quality of edits.\n\n"
        f"{prev_meta_section}\n\n"
        f"## Longitudinal Comparison (same tasks, two last-step skills)\n"
        f"{comparison_text}"
    )

    for attempt in range(1 + max(int(parse_retries or 0), 0)):
        try:
            response, _ = chat_optimizer(
                system=actual_system,
                user=user,
                max_completion_tokens=16384,
                retries=3,
                stage="meta_skill",
            )
            result = extract_json(response)
            content = content_text(result.get("meta_skill_content")) if result else ""
            if content:
                return {
                    "reasoning": content_text(result.get("reasoning")),
                    "meta_skill_content": content,
                }
            if parse_retries:
                print(
                    f"    [meta skill] attempt {attempt + 1}: no parsable "
                    f"meta_skill_content ({len(response or '')} chars returned)"
                )
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            break

    return None
