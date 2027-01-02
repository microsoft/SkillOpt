"""SkillOpt-Sleep — dream + associative recall for nightly consolidation.

Two opt-in mechanisms (both default OFF, so the cycle is unchanged unless the
user enables them) that the deployment experiments validated:

  * dream rollouts  — run each task K times and learn from the good-vs-bad
    contrast (set ``dream_rollouts > 1``). Stronger signal than one failure.
  * associative recall — each night, pull the K past tasks most similar to
    tonight's new ones into the dream (set ``recall_k > 0``). Replays relevant
    experience without re-running the whole history.

``dream_consolidate`` wires recall + synthetic augmentation + multi-rollout
consolidation and is called by BOTH the shipped plugin cycle and the benchmark
experiment harness, so the reported numbers exercise the exact code the plugin
runs. Pure-stdlib, zero research/private dependency.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from skillopt_sleep import cjk
from skillopt_sleep.consolidate import (
    ConsolidationResult,
    consolidate,
    task_content_key,
)
from skillopt_sleep.types import TaskRecord

# ── synthetic augmentation ("dream up" variants of today's tasks) ─────────────

_WRAPPERS = [
    "(quick one) {q}",
    "Please handle this request: {q}",
    "For the daily report: {q}",
]


def dream_augment(real_tasks: List[TaskRecord], *, factor: int = 1) -> List[TaskRecord]:
    """Create synthetic TRAIN variants of real tasks (origin='dream').

    A light, deterministic rephrasing. Dream tasks are training-only — they
    carry split='train' and never enter the val/test slices the gate scores on.
    """
    out: List[TaskRecord] = []
    for t in real_tasks:
        for k in range(max(0, factor)):
            w = _WRAPPERS[k % len(_WRAPPERS)]
            out.append(TaskRecord(
                id=f"{t.id}_dream{k}", project=t.project,
                intent=w.format(q=t.intent), context_excerpt=t.context_excerpt,
                reference_kind=t.reference_kind, reference=t.reference,
                judge=dict(t.judge), system=t.system,
                tags=list(t.tags) + ["dream"], split="train",
                origin="dream", derived_from=t.id,
                source_sessions=list(t.source_sessions),
                skill_hint=t.skill_hint,
            ))
    return out


# ── associative recall (experience replay of similar past tasks) ──────────────

def _tokens(text: str) -> set:
    if not cjk.has_cjk(text):
        return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}
    return cjk.tokenize(text)


def _normalize_split(value: str) -> str:
    return {"replay": "train", "holdout": "val"}.get(value, value)


def recall_similar(
    new_tasks: List[TaskRecord],
    history: List[TaskRecord],
    k: int,
    *,
    exclude_ids: Optional[set[str]] = None,
    exclude_tasks: Optional[List[TaskRecord]] = None,
) -> List[TaskRecord]:
    """Return the ``k`` historical tasks most lexically similar to any of
    tonight's ``new_tasks`` (max Jaccard token overlap). Recalled tasks are
    returned as training material (split='train'); deterministic, stdlib-only.

    Archived val/test tasks are never recalled, and ``exclude_ids`` blocks
    tonight's held-out ids (and their ``derived_from`` sources) from re-entering
    the training pool. Ids alone are not enough: the archive is shared across
    projects and ids hash the project with the intent, so ``exclude_tasks``
    also blocks any archived task whose :func:`task_content_key` matches one of
    the given (held-out) tasks.
    """
    if not history or k <= 0 or not new_tasks:
        return []
    blocked = set(exclude_ids or ())
    blocked_keys = {task_content_key(t) for t in (exclude_tasks or ())}
    for t in new_tasks:
        blocked.add(t.id)
        if t.derived_from:
            blocked.add(t.derived_from)
    new_tok = [_tokens(t.intent) for t in new_tasks]
    scored = []
    seen: set[str] = set()
    # A recurring request is archived once per night under the same id. Score
    # its newest copy only, so one task cannot fill several of the k slots.
    for h in reversed(history):
        if h.id in blocked or task_content_key(h) in blocked_keys:
            continue
        if _normalize_split(h.split) in ("val", "test"):
            continue
        ht = _tokens(h.intent)
        if not ht:
            continue
        if h.id in seen:
            continue
        seen.add(h.id)
        sim = max(((len(ht & nt) / len(ht | nt)) if (ht | nt) else 0.0) for nt in new_tok)
        scored.append((sim, h.id, h))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for sim, _id, h in scored[:max(0, k)]:
        if sim <= 0.0:
            break
        # recall as training material; copy so the source archive is untouched
        out.append(TaskRecord(
            id=f"recall:{h.id}", project=h.project, intent=h.intent,
            context_excerpt=h.context_excerpt, reference_kind=h.reference_kind,
            reference=h.reference, judge=dict(h.judge), system=h.system,
            tags=list(h.tags) + ["recall"], split="train", origin="real",
            derived_from=h.id,
            source_sessions=list(h.source_sessions),
            skill_hint=h.skill_hint,
        ))
    return out


# ── the shared nightly consolidation step ─────────────────────────────────────

def dream_consolidate(
    backend,
    tasks: List[TaskRecord],
    skill: str,
    memory: str,
    *,
    history_tasks: Optional[List[TaskRecord]] = None,
    recall_k: int = 0,
    dream_rollouts: int = 1,
    dream_factor: int = 0,
    edit_budget: int = 4,
    gate_metric: str = "mixed",
    gate_mixed_weight: float = 0.5,
    gate_no_regression: bool = False,
    gate_edit_ablation: bool = False,
    gate_train_check: bool = False,
    gate_train_margin: float = 0.1,
    gate_mode: str = "on",
    evolve_skill: bool = True,
    evolve_memory: bool = True,
    night: int = 1,
    budget_exhausted: Optional[Callable[[], bool]] = None,
    edit_ablation_queue: Optional[List[Callable[[], bool]]] = None,
    skill_name: str = "",
) -> ConsolidationResult:
    """Recall similar past experience + dream synthetic variants, then run one
    gated consolidation epoch over the enlarged training pool.

    ``tasks`` is the split-tagged pool for tonight (train + val); recall and
    augmentation only enlarge the TRAIN split, so the val slice the gate scores
    on is never polluted. With ``recall_k=0`` and ``dream_rollouts=1`` (the
    defaults) this is exactly the previous single-shot ``consolidate``.
    ``budget_exhausted``, ``edit_ablation_queue`` and ``skill_name`` are passed
    through to ``consolidate``.
    """
    train = [t for t in tasks if t.split == "train"]
    enlarged = list(tasks)
    if recall_k > 0 and history_tasks:
        # Block held-out tasks by id AND by content: the archive is shared
        # across projects, so tonight's val task can be archived under another
        # project's id.
        held_out = [
            t for t in tasks if _normalize_split(t.split) in ("val", "test")
        ]
        held_out_ids = {t.id for t in held_out}
        for t in tasks:
            if t.derived_from:
                held_out_ids.add(t.derived_from)
        enlarged += recall_similar(
            train, history_tasks, recall_k,
            exclude_ids=held_out_ids, exclude_tasks=held_out,
        )
    if dream_factor > 0:
        seed = [t for t in enlarged if t.split == "train" and t.origin != "dream"]
        enlarged += dream_augment(seed, factor=dream_factor)
    return consolidate(
        backend, enlarged, skill, memory,
        edit_budget=edit_budget, gate_metric=gate_metric,
        gate_mixed_weight=gate_mixed_weight,
        gate_no_regression=gate_no_regression,
        gate_edit_ablation=gate_edit_ablation,
        gate_train_check=gate_train_check, gate_train_margin=gate_train_margin,
        gate_mode=gate_mode,
        rollouts_k=dream_rollouts, evolve_skill=evolve_skill,
        evolve_memory=evolve_memory, night=night,
        budget_exhausted=budget_exhausted,
        edit_ablation_queue=edit_ablation_queue,
        skill_name=skill_name,
    )
