"""ReflACT Slow Update — epoch-level longitudinal skill refinement.

At the end of each epoch, the slow update compares rollout performance of the
same sample set under the previous epoch's skill vs. the current epoch's skill
(Markov: only adjacent epochs). A optimizer analyzes regressions, improvements,
and persistent failures, then writes a free-form guidance block into a
**protected** section of the skill document. This section cannot be modified by
step-level analyst edits — only the slow update process overwrites it.

Public API
----------
- :func:`inject_empty_slow_update_field` — add empty placeholder (epoch 1)
- :func:`extract_slow_update_field`      — read current content
- :func:`replace_slow_update_field`      — overwrite content
- :func:`has_slow_update_field`          — check if markers are present
- :func:`build_comparison_text`          — format side-by-side rollout results
- :func:`run_slow_update`               — optimizer call to produce guidance
"""
from __future__ import annotations

import json
import os
import traceback
from typing import Any

from skillopt.envs.task_output import (
    confined_legacy_task_output_dir,
    task_output_segment,
)
from skillopt.model import chat_optimizer
from skillopt.optimizer.appendix import APPENDIX_END, APPENDIX_START
from skillopt.prompts import load_prompt
from skillopt.utils import extract_json

# ── Protected field markers ─────────────────────────────────────────────────

SLOW_UPDATE_START = "<!-- SLOW_UPDATE_START -->"
SLOW_UPDATE_END = "<!-- SLOW_UPDATE_END -->"

# ── Field manipulation helpers ──────────────────────────────────────────────


def content_text(value: object) -> str:
    """Return a model-provided text field as stripped text, or ``""`` if unusable.

    A list of strings (a common model deviation for bullet-style guidance) is
    joined one item per line. Anything else that is not a string, such as
    ``None``, a dict or a number, is unusable rather than written as its repr.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "\n".join(item.strip() for item in value if item.strip())
    return ""


def has_slow_update_field(skill: str) -> bool:
    start = skill.find(SLOW_UPDATE_START)
    return start != -1 and skill.find(SLOW_UPDATE_END, start + len(SLOW_UPDATE_START)) != -1


def inject_empty_slow_update_field(skill: str) -> str:
    if has_slow_update_field(skill):
        return skill
    block = (
        f"\n\n{SLOW_UPDATE_START}\n"
        f"{SLOW_UPDATE_END}\n"
    )
    return skill.rstrip() + block


def extract_slow_update_field(skill: str) -> str:
    start = skill.find(SLOW_UPDATE_START)
    if start == -1:
        return ""
    inner_start = start + len(SLOW_UPDATE_START)
    end = skill.find(SLOW_UPDATE_END, inner_start)
    if end == -1:
        return ""
    return skill[inner_start:end].strip()


def _strip_all_slow_update_fields(skill: str) -> str:
    """Remove every SLOW_UPDATE_START/END pair (and content between) from *skill*."""
    while True:
        start = skill.find(SLOW_UPDATE_START)
        if start == -1:
            break
        end = skill.find(SLOW_UPDATE_END, start)
        if end == -1:
            # Orphan start marker — remove it
            skill = skill[:start] + skill[start + len(SLOW_UPDATE_START):]
            break
        skill = skill[:start] + skill[end + len(SLOW_UPDATE_END):]
    # Clean up stray end markers
    skill = skill.replace(SLOW_UPDATE_END, "")
    # Collapse excess blank lines left behind
    while "\n\n\n" in skill:
        skill = skill.replace("\n\n\n", "\n\n")
    return skill.rstrip()


def _strip_protected_markers(text: str) -> str:
    """Remove protected-region markers so guidance cannot close the region early."""
    for marker in (SLOW_UPDATE_START, SLOW_UPDATE_END, APPENDIX_START, APPENDIX_END):
        text = text.replace(marker, "")
    return text


def replace_slow_update_field(skill: str, new_content: str) -> str:
    # Remove all existing slow update regions first to guarantee exactly one.
    skill = _strip_all_slow_update_fields(skill)
    block = (
        f"\n\n{SLOW_UPDATE_START}\n"
        f"{_strip_protected_markers(new_content).strip()}\n"
        f"{SLOW_UPDATE_END}\n"
    )
    return skill + block


# ── Comparison text builder ─────────────────────────────────────────────────


# NOTE: Character-length limits on the comparison samples fed to the slow-update /
# meta-skill optimizer have been REMOVED. Previously a whole-trajectory cap plus
# per-field caps (cmd/obs/reasoning/etc.) and comparison-metadata caps
# (task/answer/fail_reason) trimmed this context to save optimizer tokens and
# speed up the call. They never affected what gets written into the skill — only
# how much longitudinal context the optimizer sees. We now pass everything through
# at full length: the comparison input is as long as the source data is.


def _clip_text(value, limit: int | None = None) -> str:
    # Truncation disabled: return the full text. The `limit` argument is kept only
    # for call-site compatibility and is intentionally ignored (see NOTE above).
    if value is None:
        return ""
    return str(value)


def _clip_middle(text: str, limit: int) -> str:
    """Keep the head and tail of ``text`` within ``limit`` chars.

    The head carries the task and API discovery, the tail the final actions and
    the verification outcome; the dropped middle is marked with its size.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    marker = "\n[... {n} chars omitted to fit the optimizer context ...]\n"
    keep = max(limit - len(marker.format(n=len(text))), 0)
    head = keep // 2
    tail = keep - head
    omitted = len(text) - head - tail
    return text[:head] + marker.format(n=omitted) + (text[-tail:] if tail else "")


def _fair_caps(lengths: list[int], budget: int) -> int:
    """Return one per-item cap so that sum(min(len, cap)) <= budget (water-filling).

    Short items keep their full length; only the longest ones are clipped.
    """
    if sum(lengths) <= budget:
        return max(lengths, default=0)
    remaining = budget
    ordered = sorted(lengths)
    for i, n in enumerate(ordered):
        share = remaining // (len(ordered) - i)
        if n > share:
            return share
        remaining -= n
    return max(ordered, default=0)


def _read_trajectory(rollout_dir: str, task_id: str) -> str:
    """Read and format a single trajectory from a rollout directory."""
    segment = task_output_segment(task_id, map_unsafe=True)
    conv_path = os.path.join(rollout_dir, "predictions", segment, "conversation.json")
    if not os.path.exists(conv_path) and segment != task_id:
        try:
            legacy_dir = confined_legacy_task_output_dir(rollout_dir, task_id)
        except ValueError:
            pass
        else:
            legacy_path = os.path.join(legacy_dir, "conversation.json")
            if os.path.exists(legacy_path):
                conv_path = legacy_path
    if not os.path.exists(conv_path):
        return "(trajectory not available)"
    try:
        with open(conv_path) as f:
            conversation = json.load(f)
    except Exception:
        return "(trajectory read error)"
    if not conversation:
        return "(empty trajectory)"

    lines: list[str] = []
    for entry in conversation:
        if not isinstance(entry, dict):
            continue
        # Per-field truncation removed: feed each step's full cmd/obs/reasoning/
        # action/feedback/content (see NOTE above).
        if entry.get("type") == "tool_call":
            cmd = _clip_text(entry.get("cmd"))
            obs = _clip_text(entry.get("obs"))
            lines.append(f"[action] {cmd}")
            lines.append(f"[obs]    {obs}")
        elif "action" in entry and "env_feedback" in entry:
            step = entry.get("step", "?")
            reasoning = _clip_text(entry.get("reasoning"))
            action = _clip_text(entry.get("action"))
            feedback = _clip_text(entry.get("env_feedback"))
            if reasoning:
                lines.append(f"[step {step} think] {reasoning}")
            lines.append(f"[step {step} action] {action}")
            lines.append(f"[step {step} obs]    {feedback}")
        elif entry.get("role") == "system":
            msg = _clip_text(entry.get("content"))
            lines.append(f"[verification] {msg}")
        else:
            msg = _clip_text(entry.get("content"))
            role = entry.get("role", "agent")
            lines.append(f"[{role}] {msg}")

    # Whole-trajectory truncation removed: return the full formatted trajectory.
    return "\n".join(lines)


# ── Structured comparison pairs ─────────────────────────────────────────────


def _is_result_success(res: dict | Any) -> bool:
    """Determine whether a rollout result indicates success.

    Strictly requires the 'hard' key to be a finite numeric or boolean value in [0, 1].
    Fails closed for strings, non-finite values, out-of-range values, or missing fields.
    """
    if not res or not isinstance(res, dict):
        return False
    hard_val = res.get("hard")
    if isinstance(hard_val, (bool, int, float)) and not isinstance(hard_val, str):
        import math
        if math.isfinite(hard_val) and 0.0 <= hard_val <= 1.0:
            return float(hard_val) >= 0.5
    return False


def _get_soft_score(res: dict | Any) -> float:
    """Safely extract the soft score from a rollout result.

    Strictly requires the 'soft' key to be a finite numeric or boolean value in [0, 1].
    Fails closed to 0.0 for strings, non-finite values, out-of-range values, or missing fields.
    """
    if not res or not isinstance(res, dict):
        return 0.0
    soft_val = res.get("soft")
    if isinstance(soft_val, (bool, int, float)) and not isinstance(soft_val, str):
        import math
        if math.isfinite(soft_val) and 0.0 <= soft_val <= 1.0:
            return float(soft_val)
    return 0.0


def build_comparison_pairs(
    results_prev: list[dict],
    results_curr: list[dict],
    items: list[dict],
    prev_rollout_dir: str = "",
    curr_rollout_dir: str = "",
) -> list[dict]:
    """Build a structured list of per-sample comparison entries.

    Each entry bundles the original item, both rollout results, the change
    category, and both trajectories into one dict — the single source of
    truth for this sample's longitudinal comparison.

    Returns
    -------
    list[dict]
        One dict per sample with keys:
        ``id, task, category, prev, curr, prev_trajectory, curr_trajectory``
    """
    prev_by_id = {str(r["id"]): r for r in results_prev}
    curr_by_id = {str(r["id"]): r for r in results_curr}

    pairs: list[dict] = []
    for item in items:
        tid = str(item.get("id", ""))
        prev = prev_by_id.get(tid, {})
        curr = curr_by_id.get(tid, {})
        prev_ok = _is_result_success(prev)
        curr_ok = _is_result_success(curr)

        if not prev_ok and curr_ok:
            category = "improved"
        elif prev_ok and not curr_ok:
            category = "regressed"
        elif not prev_ok and not curr_ok:
            category = "persistent_fail"
        else:
            category = "stable_success"

        pairs.append({
            "id": tid,
            "task": item.get("question", item.get("task_description", item.get("instruction", tid))),
            "category": category,
            "prev": {
                "hard": int(prev_ok),
                "soft": _get_soft_score(prev),
                "predicted_answer": prev.get("predicted_answer", prev.get("answer", "N/A")),
                "fail_reason": prev.get("fail_reason", ""),
            },
            "curr": {
                "hard": int(curr_ok),
                "soft": _get_soft_score(curr),
                "predicted_answer": curr.get("predicted_answer", curr.get("answer", "N/A")),
                "fail_reason": curr.get("fail_reason", ""),
            },
            "prev_trajectory": (
                _read_trajectory(prev_rollout_dir, tid) if prev_rollout_dir else ""
            ),
            "curr_trajectory": (
                _read_trajectory(curr_rollout_dir, tid) if curr_rollout_dir else ""
            ),
        })

    return pairs


def save_comparison_pairs(pairs: list[dict], out_path: str) -> None:
    """Persist comparison pairs to JSON (without trajectory text to save space)."""
    slim = []
    for p in pairs:
        slim.append({
            "id": p["id"],
            "task": p["task"],
            "category": p["category"],
            "prev": p["prev"],
            "curr": p["curr"],
        })
    with open(out_path, "w") as f:
        json.dump(slim, f, ensure_ascii=False, indent=2)


def format_comparison_text(pairs: list[dict], traj_char_budget: int = 0) -> str:
    """Format structured comparison pairs into optimizer-readable text.

    ``traj_char_budget`` (``optimizer.longitudinal_traj_char_budget``): 0 shows
    every trajectory at full length. >0 gives the shown trajectories together at
    most this many chars; the longest ones are middle-clipped to a common cap
    (see ``_fair_caps``) and short ones stay whole.
    """
    traj_cap = 0
    if traj_char_budget and traj_char_budget > 0:
        shown = [
            len(p[k]) for p in pairs
            if p.get("category") in ("regressed", "persistent_fail", "improved")
            for k in ("prev_trajectory", "curr_trajectory") if p.get(k)
        ]
        if sum(shown) > traj_char_budget:
            traj_cap = _fair_caps(shown, traj_char_budget)
            print(
                f"    [longitudinal] {len(shown)} trajectories, {sum(shown)} chars "
                f"> budget {traj_char_budget}; middle-clipping each to <= {traj_cap} chars"
            )
    by_cat: dict[str, list[dict]] = {
        "regressed": [],
        "persistent_fail": [],
        "improved": [],
        "stable_success": [],
    }
    for p in pairs:
        by_cat.setdefault(p["category"], []).append(p)

    total = len(pairs)
    parts = [
        f"## Longitudinal Comparison Summary\n"
        f"Total samples: {total}\n"
        f"- Improved (wrong→right): {len(by_cat['improved'])}\n"
        f"- Regressed (right→wrong): {len(by_cat['regressed'])}\n"
        f"- Persistent failures (wrong→wrong): {len(by_cat['persistent_fail'])}\n"
        f"- Stable successes (right→right): {len(by_cat['stable_success'])}\n"
    ]

    categories = [
        ("regressed", "Regressions (right→wrong) — HIGHEST PRIORITY", True),
        ("persistent_fail", "Persistent Failures (wrong→wrong)", True),
        ("improved", "Improvements (wrong→right)", True),
        ("stable_success", "Stable Successes (right→right)", False),
    ]

    for cat_key, label, show_traj in categories:
        entries = by_cat[cat_key]
        if not entries:
            parts.append(f"### {label}\n(none)\n")
            continue

        lines = [f"### {label}"]
        for e in entries:
            prev = e["prev"]
            curr = e["curr"]
            lines.append(
                f"\n#### Task {e['id']}: {e['task']}\n"
                f"- Prev epoch: {'PASS' if prev['hard'] else 'FAIL'} "
                f"(soft={prev['soft']:.2f}) — answer: {str(prev['predicted_answer'])}\n"
                f"- Curr epoch: {'PASS' if curr['hard'] else 'FAIL'} "
                f"(soft={curr['soft']:.2f}) — answer: {str(curr['predicted_answer'])}"
            )
            if curr.get("fail_reason"):
                lines.append(f"- Curr fail reason: {curr['fail_reason']}")
            if prev.get("fail_reason") and not prev["hard"]:
                lines.append(f"- Prev fail reason: {prev['fail_reason']}")

            if show_traj:
                if e.get("prev_trajectory"):
                    lines.append(
                        f"\n**Previous epoch trajectory:**\n```\n{_clip_middle(e['prev_trajectory'], traj_cap)}\n```"
                    )
                if e.get("curr_trajectory"):
                    lines.append(
                        f"\n**Current epoch trajectory:**\n```\n{_clip_middle(e['curr_trajectory'], traj_cap)}\n```"
                    )

        parts.append("\n".join(lines))

    return "\n\n".join(parts)



# ── Optimizer call ────────────────────────────────────────────────────────────


def run_slow_update(
    skill_content: str,
    results_prev: list[dict],
    results_curr: list[dict],
    items: list[dict],
    *,
    prev_skill: str = "",
    prev_slow_update_content: str = "",
    prev_rollout_dir: str = "",
    curr_rollout_dir: str = "",
    comparison_pairs: list[dict] | None = None,
    system_prompt: str | None = None,
    traj_char_budget: int = 0,
    parse_retries: int = 0,
) -> dict | None:
    """Run the slow update optimizer call for one epoch boundary.

    ``traj_char_budget`` caps the trajectories in the comparison text (0 =
    unlimited). ``parse_retries`` re-asks when the answer has no parsable content
    (0 = a single attempt). A failed optimizer call is still logged and returns
    None.

    Parameters
    ----------
    skill_content : str
        Current epoch's skill (after fast updates).
    results_prev : list[dict]
        Rollout results of the 20 samples under previous epoch's skill.
    results_curr : list[dict]
        Rollout results of the 20 samples under current epoch's skill.
    items : list[dict]
        The 20 sample items used for comparison.
    prev_skill : str
        Previous epoch's skill content.
    prev_slow_update_content : str
        The slow update guidance from the previous epoch (to reflect on).
    prev_rollout_dir : str
        Path to previous epoch rollout output (contains predictions/).
    curr_rollout_dir : str
        Path to current epoch rollout output (contains predictions/).
    system_prompt : str | None
        Custom system prompt override.

    Returns
    -------
    dict | None
        Conforms to :class:`~skillopt.types.SlowUpdateResult`:
        ``{"reasoning": str, "slow_update_content": str}`` or ``None``.
    """
    actual_system = system_prompt if system_prompt is not None else load_prompt("slow_update")

    pairs = comparison_pairs
    if pairs is None:
        pairs = build_comparison_pairs(
            results_prev, results_curr, items,
            prev_rollout_dir=prev_rollout_dir,
            curr_rollout_dir=curr_rollout_dir,
        )
    comparison_text = format_comparison_text(pairs, traj_char_budget=traj_char_budget)

    prev_guidance_section = (
        prev_slow_update_content.strip()
        if prev_slow_update_content and prev_slow_update_content.strip()
        else "(No previous guidance — this is the first slow update.)"
    )

    user = (
        f"## Previous Epoch's Skill\n{prev_skill}\n\n"
        f"## Current Epoch's Skill\n{skill_content}\n\n"
        f"## Previous Slow Update Guidance\n"
        f"The following guidance was active during the current epoch. "
        f"Reflect on its effectiveness before writing the new version.\n\n"
        f"{prev_guidance_section}\n\n"
        f"## Longitudinal Comparison (same 20 tasks, two skill versions)\n"
        f"{comparison_text}"
    )

    for attempt in range(1 + max(int(parse_retries or 0), 0)):
        try:
            response, _ = chat_optimizer(
                system=actual_system,
                user=user,
                max_completion_tokens=16384,
                retries=3,
                stage="slow_update",
            )
            result = extract_json(response)
            content = content_text(result.get("slow_update_content")) if result else ""
            if content:
                return {
                    "reasoning": content_text(result.get("reasoning")),
                    "slow_update_content": content,
                }
            if parse_retries:
                print(
                    f"    [slow update] attempt {attempt + 1}: no parsable "
                    f"slow_update_content ({len(response or '')} chars returned)"
                )
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            break

    return None
