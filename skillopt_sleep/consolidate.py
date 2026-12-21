"""SkillOpt-Sleep — Stage 4: consolidate (one SkillOpt epoch).

This is the core that makes nightly evolution *safe*: it proposes bounded
edits from replayed failures, applies them to a candidate skill/memory, then
**gates** the candidate on a held-out slice of the user's own tasks. Only a
candidate that strictly improves the held-out score is accepted — the SkillOpt
validation gate, vendored self-contained in ``skillopt_sleep.gate``.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from skillopt_sleep.backend import Backend, CursorBackendError

# Self-contained validation gate (vendored from SkillOpt; zero dependency on the
# research package, so this open-source tool stays decoupled from the paper code).
from skillopt_sleep.gate import evaluate_gate, select_gate_score
from skillopt_sleep.handoff_backend import PendingCalls
from skillopt_sleep.memory import apply_edits_detailed
from skillopt_sleep.replay import aggregate_scores, replay_batch
from skillopt_sleep.staging import StagingError
from skillopt_sleep.types import (
    EditRecord,
    ReplayResult,
    TaskRecord,
    attach_edit_provenance,
)

_HAVE_REPO_GATE = True

# gate_action of an epoch that never ran because the token budget was spent.
# Its scores were not measured, so callers must not report them as results.
BUDGET_EXHAUSTED = "budget_exhausted"

# The training-side check rejects only when at least this many more training
# tasks got worse than got better. A task counts as worse on any strict
# decrease of its gate score, so under ``gate_metric: hard`` one task flipping
# can never decide a night on its own. Under ``soft`` and ``mixed`` a small
# soft-score change on a second task counts as well.
TRAIN_CHECK_MIN_NET_REGRESSED = 2


def _finite_score(value: float) -> float | None:
    """Return a JSON-safe score, preserving finite values only."""
    return value if math.isfinite(value) else None


@dataclass
class ConsolidationResult:
    accepted: bool
    gate_action: str
    baseline_score: float
    candidate_score: float
    new_skill: str
    new_memory: str
    applied_edits: List[EditRecord]
    rejected_edits: List[EditRecord]
    holdout_baseline: float
    holdout_candidate: float
    # ── observability (so a 0.0->0.0 night is self-diagnosing, not a black box) ──
    # Edits that changed nothing (anchor not found, or a duplicate add). They are
    # neither applied nor gate-rejected, so without this list they would vanish
    # from the report and the night would look like the optimizer produced less
    # than it did.
    unmatched_edits: List[EditRecord] = field(default_factory=list)
    holdout_detail: List[dict] = field(default_factory=list)  # per val task: hard/soft/resp/why
    reflect_raw: str = ""        # the optimizer's last raw reply (empty => reflect produced nothing)
    call_error: str = ""         # backend's last call error (timeout/auth/empty)
    # True when the gate's val slice was not disjoint from the tasks reflect
    # saw, so its comparison cannot detect overfitting. A night in this state
    # stages edits but never certifies them.
    holdout_leaked: bool = False
    # Each gated candidate carries the task-level comparison that produced its
    # decision. This includes rejected intermediate skill/memory trials and the
    # fresh final replay, so aggregate changes never hide an individual task.
    # Keep new optional fields last to preserve positional construction.
    gate_trials: List[dict] = field(default_factory=list)
    # Steps that never started because the caller's token budget was spent.
    budget_skipped: List[str] = field(default_factory=list)


def task_content_key(task: TaskRecord) -> Tuple[str, str]:
    """What a task asks, independent of its id.

    Task ids hash the project with the intent and differ between miners, so
    two records of the same request can carry different ids. The key is the
    case- and whitespace-normalized intent plus context excerpt.
    """
    def _norm(text: str) -> str:
        return " ".join(str(text or "").lower().split())

    return _norm(task.intent), _norm(task.context_excerpt)


def _split(tasks: List[TaskRecord]) -> Tuple[List[TaskRecord], List[TaskRecord], bool]:
    """Return ``(train_tasks, val_tasks, holdout_leaked)``.

    train drives reflect; val gates updates. test is held out entirely from
    consolidation and is scored by the caller. Accepts legacy split names
    (replay->train, holdout->val) for robustness.

    ``holdout_leaked`` is True when val is not disjoint from train — i.e. the
    gate would score the very tasks the edits were derived from. Disjointness
    is checked by id AND by :func:`task_content_key`, so a val task's twin
    under another id (for example one recalled from another project's archive)
    also counts as a leak. A single mined
    task that carries a train/val (or legacy) split always lands here; a lone
    ``test`` task instead yields empty train/val and no gate, so it is not
    flagged as leaked. Such a non-disjoint comparison cannot detect overfitting,
    so the caller must not treat it as validation.
    """
    def _norm(s: str) -> str:
        return {"replay": "train", "holdout": "val"}.get(s, s)

    train = [t for t in tasks if _norm(t.split) == "train"]
    val = [t for t in tasks if _norm(t.split) == "val"]
    leaked = False
    # Be robust if a split is empty: fall back so a night still does something,
    # but never silently use test as train or val. An all-test batch therefore
    # returns empty train/val (caller scores test separately; gate is a no-op).
    if not val:
        # Prefer train as the gate reference; otherwise any non-test tasks.
        # Do not fall back to the full task list (that would leak held-out test).
        val = train or [t for t in tasks if _norm(t.split) != "test"]
        leaked = bool(val)
    if not train:
        train = val
        leaked = leaked or bool(train)
    if not leaked and train and val:
        train_ids = {t.id for t in train}
        train_keys = {task_content_key(t) for t in train}
        if any(t.id in train_ids or task_content_key(t) in train_keys for t in val):
            leaked = True
    return train, val, leaked


def _holdout_detail(pairs: List[Tuple[TaskRecord, ReplayResult]]) -> List[dict]:
    """Per-task held-out evidence so a 0.0 night explains itself: was the
    response empty (backend call failed) or non-empty-but-failing-checks
    (judge too strict / edit didn't help)? The two need opposite fixes."""
    out: List[dict] = []
    for t, r in pairs:
        resp = r.response or ""
        out.append({
            "id": t.id,
            "reference_kind": t.reference_kind,
            "hard": r.hard,
            "soft": r.soft,
            "response_len": len(resp),
            "response_head": resp[:200],
            "why": (r.fail_reason or r.judge_rationale or "")[:200],
        })
    return out


def _task_deltas(
    tasks: List[TaskRecord],
    baseline_pairs: List[Tuple[TaskRecord, ReplayResult]],
    candidate_pairs: List[Tuple[TaskRecord, ReplayResult]],
    metric: str,
    mixed_weight: float,
) -> List[dict]:
    """Compare candidate scores with the matching baseline validation tasks."""

    def aligned_results(pairs: List[Tuple[TaskRecord, ReplayResult]]) -> Iterator[ReplayResult | None]:
        # replay_batch returns the original records in input order. A task
        # file can reuse an ID, and a caller can repeat the same record.
        # Consume each result once, leaving missing rows unscored.
        by_record: dict[int, deque[ReplayResult]] = defaultdict(deque)
        for record, result in pairs:
            by_record[id(record)].append(result)
        for record in tasks:
            results = by_record[id(record)]
            yield results.popleft() if results else None

    out: List[dict] = []
    for task, baseline, candidate in zip(tasks, aligned_results(baseline_pairs), aligned_results(candidate_pairs)):
        baseline_score = (
            select_gate_score(baseline.hard, baseline.soft, metric, mixed_weight)
            if baseline is not None
            else None
        )
        candidate_score = (
            select_gate_score(candidate.hard, candidate.soft, metric, mixed_weight)
            if candidate is not None
            else None
        )
        if baseline_score is None or candidate_score is None:
            out.append({
                "task_id": task.id,
                "tags": list(task.tags or []),
                "baseline_score": baseline_score,
                "candidate_score": candidate_score,
                "status": "regressed",
                "scores_are_finite": False,
            })
            continue
        scores_are_finite = math.isfinite(baseline_score) and math.isfinite(
            candidate_score
        )
        if not scores_are_finite:
            # The aggregate gate already rejects NaN, but +inf could otherwise
            # look like an improvement. Strict mode treats any malformed task
            # comparison as a regression and therefore fails closed.
            status = "regressed"
        elif candidate_score > baseline_score:
            status = "improved"
        elif candidate_score < baseline_score:
            status = "regressed"
        else:
            status = "unchanged"
        out.append({
            "task_id": task.id,
            "tags": list(task.tags or []),
            "baseline_score": _finite_score(baseline_score),
            "candidate_score": _finite_score(candidate_score),
            "status": status,
            "scores_are_finite": scores_are_finite,
        })
    return out


def _ablation_observed_change(
    score_with: float | None,
    score_without: float | None,
    task_rows: List[dict],
) -> str:
    """Name how the gate score with one edit compares to the score without it.

    ``higher_with_edit`` means the candidate scored higher with the edit than
    without it, ``lower_with_edit`` the reverse, and ``no_change`` that the two
    scores are equal. This is one observation, not a causal attribution: the
    "with" score is the replay that passed the gate, the "without" score is a
    single further replay. A comparison with a missing or non-finite score
    observes nothing, so it is ``unmeasured``.
    """
    if score_with is None or score_without is None:
        return "unmeasured"
    if not (math.isfinite(score_with) and math.isfinite(score_without)):
        return "unmeasured"
    if any(not row.get("scores_are_finite", True) for row in task_rows):
        return "unmeasured"
    if score_with > score_without:
        return "higher_with_edit"
    if score_with < score_without:
        return "lower_with_edit"
    return "no_change"


def _ablation_task_changes(task_rows: List[dict]) -> List[dict]:
    """Keep the validation tasks whose score differs with and without an edit."""
    return [
        {
            "task_id": row["task_id"],
            "tags": row["tags"],
            "score_without": row["baseline_score"],
            "score_with": row["candidate_score"],
            "status": row["status"],
        }
        for row in task_rows
        if row["status"] != "unchanged"
    ]


def run_edit_ablations(queue: List[Callable[[], bool]]) -> bool:
    """Run edit ablations that ``consolidate`` deferred, then empty the queue.

    A caller that runs several consolidations under one token budget passes
    the same list to each as ``edit_ablation_queue`` and calls this once every
    decision that reads the budget has been made. Returns True when at least
    one ablation replay was skipped because the budget was spent.
    """
    budget_skipped = False
    while queue:
        run = queue.pop(0)
        budget_skipped = run() or budget_skipped
    return budget_skipped


def train_check_enabled(value: object) -> bool:
    """Validate ``gate_train_check``: ``True``, ``False`` or ``None`` (off)."""
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"gate_train_check must be true or false, got {value!r}")
    return value


def train_check_margin(value: object) -> float:
    """Validate ``gate_train_margin``: a finite number in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"gate_train_margin must be a number between 0 and 1, got {value!r}"
        )
    margin = float(value)
    if not math.isfinite(margin) or not 0.0 <= margin <= 1.0:
        raise ValueError(
            f"gate_train_margin must be a number between 0 and 1, got {value!r}"
        )
    return margin


def _training_check(
    tasks: List[TaskRecord],
    baseline_pairs: List[Tuple[TaskRecord, ReplayResult]],
    candidate_pairs: List[Tuple[TaskRecord, ReplayResult]],
    metric: str,
    mixed_weight: float,
    margin: float,
) -> dict:
    """Compare a candidate with the current documents on tonight's training tasks.

    These tasks are not held out: reflection drew on tonight's failures, so a
    higher score here cannot rule out overfitting and is never used to accept
    anything. A lower score is different. The tasks include the ones the
    current documents already handle, and a candidate that breaks those, or
    does clearly worse on the failures it was written to fix, is not explained
    by overfitting. So the comparison is used only to reject.

    It is baseline-relative and aggregate, and it takes two things to reject:
    the candidate's mean gate score on these tasks is lower than the current
    documents' by more than ``margin``, and at least
    ``TRAIN_CHECK_MIN_NET_REGRESSED`` more tasks got worse than got better. A
    task is worse (or better) on any strict change of its gate score, with no
    per-task tolerance: under ``hard`` that is a flip, under ``soft`` and
    ``mixed`` it can be a small change in the soft score.
    Both arms and every task-level change are returned so the decision can be
    audited. A task with a missing or malformed score counts as regressed, and
    a non-finite aggregate rejects.
    """
    base_hard, base_soft = aggregate_scores(baseline_pairs)
    cand_hard, cand_soft = aggregate_scores(candidate_pairs)
    baseline = select_gate_score(base_hard, base_soft, metric, mixed_weight)
    candidate = select_gate_score(cand_hard, cand_soft, metric, mixed_weight)
    task_deltas = _task_deltas(
        tasks, baseline_pairs, candidate_pairs, metric, mixed_weight
    )
    n_regressed = sum(1 for row in task_deltas if row["status"] == "regressed")
    n_improved = sum(1 for row in task_deltas if row["status"] == "improved")
    finite = math.isfinite(baseline) and math.isfinite(candidate)
    # The tolerance keeps a drop of exactly the margin on the tolerated side:
    # 0.8 - 0.1 is 0.7000000000000001 in floating point.
    lower = (not finite) or (baseline - candidate) > margin + 1e-9
    broad = n_regressed - n_improved >= TRAIN_CHECK_MIN_NET_REGRESSED
    return {
        "n_tasks": len(tasks),
        "n_regressed": n_regressed,
        "n_improved": n_improved,
        "min_net_regressed": TRAIN_CHECK_MIN_NET_REGRESSED,
        "margin": margin,
        "baseline_score": _finite_score(baseline),
        "candidate_score": _finite_score(candidate),
        "regressed": lower,
        "blocked": bool((not finite) or (lower and broad)),
        "task_deltas": task_deltas,
    }


def consolidate(
    backend: Backend,
    tasks: List[TaskRecord],
    skill: str,
    memory: str,
    *,
    edit_budget: int = 4,
    gate_metric: str = "mixed",
    gate_mixed_weight: float = 0.5,
    gate_no_regression: bool = False,
    gate_edit_ablation: bool = False,
    gate_train_check: bool = False,   # also reject a candidate that is worse on tonight's training tasks
    gate_train_margin: float = 0.1,   # drop in mean training-task score that is tolerated
    gate_mode: str = "on",       # "on" (hard/soft per gate_metric) | "off" (greedy)
    rollouts_k: int = 1,         # >1 => multi-rollout contrastive reflection
    evolve_skill: bool = True,
    evolve_memory: bool = True,
    night: int = 1,
    budget_exhausted: Optional[Callable[[], bool]] = None,
    edit_ablation_queue: Optional[List[Callable[[], bool]]] = None,
    skill_name: str = "",
) -> ConsolidationResult:
    """Run one consolidation epoch: reflect -> bounded edit -> gate.

    train tasks drive reflect; val tasks gate the update (test is held out by the
    caller). With ``gate_mode='off'`` edits are accepted greedily (no val-improve
    requirement) — the user opts out of hard filtering — but val scores are still
    recorded so the report shows whether quality moved.

    Skill and memory are evolved in sequence (skill first if both enabled).

    ``gate_train_check`` adds a condition to an accept. A candidate the
    validation gate would accept is also replayed on tonight's real training
    tasks (recalled tasks included, dream variants not), and is rejected when
    its mean gate score there is lower than the current documents' by more
    than ``gate_train_margin`` and at least two more of those tasks got worse
    than got better. It never accepts anything the validation gate rejected.
    Each candidate is compared with the documents it would replace, so a
    memory candidate is compared with the skill accepted earlier that night.
    It is skipped when the gate is off and when the validation slice is not
    disjoint from training. Its replay is part of the edit step that proposed
    the candidate, so its tokens count toward a night's token budget and can
    leave less for the steps that follow; rubric-judged tasks are also judged
    once more each.

    ``budget_exhausted`` is checked before the epoch starts, before each
    evolve target and before the final validation replay. Once it returns
    True, the steps that have not started are skipped and listed in
    ``budget_skipped``. A started step always finishes, so every gate decision
    still rests on complete evidence. When the final replay is skipped, the
    decision uses the validation replay that already scored the final skill
    and memory: the baseline replay, or the trial replay of the last kept edit.

    ``gate_edit_ablation`` replays, for each edit of an accepted skill or
    memory trial, the candidate without that one edit, and records the
    observed score difference on the trial under ``edit_ablation``. It runs
    only after the final decision of an accepted epoch, so no decision reads
    its rows and none of its replays spends budget a decision still needs. It
    costs up to one validation replay per edit of a multi-edit trial; the
    budget is checked before each replay, and replays that do not start are
    reported as ``unmeasured`` under a single ``edit ablation`` entry in
    ``budget_skipped``.

    One budget often spans several consolidations (the nightly aggregate run,
    then each fan-out group). Such a caller passes one list as
    ``edit_ablation_queue``: this epoch's ablation is appended to it instead
    of being run here, and the caller runs it with
    :func:`run_edit_ablations` once every consolidation has decided.

    An ablation that raises does not cost the epoch its result, on either
    path: the decision is already made. The row being measured is
    ``unmeasured`` with a note, a ``gate`` / ``edit_ablation_failed`` event is
    logged, and no further ablation replay of this epoch starts. Only
    ``PendingCalls``, ``CursorBackendError`` and ``StagingError`` propagate,
    as they do from a group in ``consolidate_groups``.

    ``skill_name`` labels this epoch's ablation events. They are logged after
    every decision, so in fan-out they sit at the end of the evidence log,
    away from their group's other events. Each one carries ``skill``,
    ``night`` and ``trial_index`` (the trial's position in ``gate_trials``),
    so it can be matched to its trial without comparing edit content. Leave
    ``skill_name`` empty for a run that is not a per-skill group.
    """
    from skillopt_sleep import evidence as evlog
    ev = evlog.get(backend)
    train_tasks, val_tasks, holdout_leaked = _split(tasks)
    gate_off = str(gate_mode).strip().lower() in {"off", "none", "false", "greedy"}
    train_check_on = train_check_enabled(gate_train_check)
    train_margin = train_check_margin(gate_train_margin) if train_check_on else 0.0
    holdout_detail: List[dict] = []
    budget_skipped: List[str] = []

    def _budget_spent(step: str) -> bool:
        if budget_exhausted is None or not budget_exhausted():
            return False
        budget_skipped.append(step)
        if ev is not None:
            ev.log("budget", "skip", step=step, night=night)
        return True

    if _budget_spent("consolidation"):
        return ConsolidationResult(
            accepted=False,
            gate_action=BUDGET_EXHAUSTED,
            baseline_score=0.0,
            candidate_score=0.0,
            new_skill=skill,
            new_memory=memory,
            applied_edits=[],
            rejected_edits=[],
            holdout_baseline=0.0,
            holdout_candidate=0.0,
            budget_skipped=budget_skipped,
        )

    # ── baseline on the VAL slice (the gate reference) ────────────────────
    # When the gate is OFF the user has opted out of holding out a validation set
    # (the daily-use design): we accept edits greedily and judge quality only on
    # the real test set, scored by the caller. So we SKIP all val scoring — it is
    # both wasted cost and contrary to the "no val set required" design.
    if gate_off:
        base_hard, base_soft = 0.0, 0.0
        base_pairs: List[Tuple[TaskRecord, ReplayResult]] = []
    else:
        evlog.set_phase(backend, "baseline_val")
        base_pairs = replay_batch(backend, val_tasks, skill, memory)
        base_hard, base_soft = aggregate_scores(base_pairs)
        holdout_detail = _holdout_detail(base_pairs)
    # Sleep consolidation defaults missing/null gate_metric to "mixed", matching sleep config.
    gate_metric = (gate_metric or "mixed").strip().lower()
    base_score = select_gate_score(base_hard, base_soft, gate_metric, gate_mixed_weight)
    if ev is not None:
        ev.log("gate", "baseline", gate_mode=("off" if gate_off else "on"),
               n_train=len(train_tasks), n_val=len(val_tasks),
               hard=base_hard, soft=base_soft, score=base_score,
               metric=gate_metric, mixed_weight=gate_mixed_weight)

    # ── reflect over TRAIN-split failures/successes ───────────────────────
    evlog.set_phase(backend, "train")
    train_pairs = replay_batch(backend, train_tasks, skill, memory)
    failures = [(t, r) for (t, r) in train_pairs if r.hard < 1.0]
    successes = [(t, r) for (t, r) in train_pairs if r.hard >= 1.0]

    cand_skill, cand_memory = skill, memory
    all_applied: List[EditRecord] = []
    all_rejected: List[EditRecord] = []
    all_unmatched: List[EditRecord] = []
    gate_trials: List[dict] = []
    current_pairs = base_pairs
    # Training-side check: tonight's real training tasks (recalled ones
    # included). Dream variants restate them and are left out. The current
    # documents' scores on these tasks are the replay that just ran.
    check_tasks: List[TaskRecord] = []
    current_train_pairs: List[Tuple[TaskRecord, ReplayResult]] = []
    if train_check_on and not gate_off and not holdout_leaked:
        check_tasks = [t for t in train_tasks if t.origin != "dream"]
        current_train_pairs = [(t, r) for (t, r) in train_pairs if t.origin != "dream"]

    def _edits_payload(edits: List[EditRecord]) -> List[dict]:
        return [{"op": e.op, "content": e.content, "anchor": e.anchor,
                 "rationale": e.rationale} for e in edits]

    # Accepted trials waiting for their edit ablation. Only bookkeeping happens
    # while the epoch is still deciding: every ablation replay is deferred
    # until after the final decision, so it cannot spend budget that the
    # memory step, the final validation replay or a later epoch still checks.
    pending_ablations: List[dict] = []

    def _ablate_edits(
        plan: dict, budget_spent: bool, failure: str
    ) -> Tuple[List[dict], bool, str]:
        """Leave-one-out replay of one accepted trial.

        For each applied edit, rebuild the candidate from the pre-trial
        document without that edit and score it on the same validation tasks.
        Two cases need no replay: the document is the same without the edit
        (another edit of the trial overrides it), and no edit is left once it
        is removed, which is the pre-trial document ``prior_pairs`` scored.

        The budget is checked before every replay. Returns the rows and
        whether the budget is spent, so a later trial does not start a replay
        the budget no longer covers.

        The epoch has already decided, so an error here must not cost it its
        result. A row whose replay or scoring raises is ``unmeasured``, the
        error is logged, and no further replay starts: ``failure`` carries the
        error to the rows and trials that follow and is returned with the
        rows. ``PendingCalls``, ``CursorBackendError`` and ``StagingError``
        still propagate, as the cycle-level control flow they are.
        """
        which = plan["which"]
        doc, new_doc, applied = plan["doc"], plan["new_doc"], plan["applied"]
        with_pairs, with_score = plan["with_pairs"], plan["with_score"]
        # Where this trial sits in the epoch's gate_trials. Ablation events are
        # logged after every decision (in fan-out, after every group), so they
        # name their trial instead of relying on their place in the log.
        trial_index = next(
            (i for i, trial in enumerate(gate_trials) if trial is plan["trial"]),
            None,
        )
        rows: List[dict] = []
        for index, edit in enumerate(applied):
            remaining = [e for j, e in enumerate(applied) if j != index]
            without_doc, still_applied, _unmatched = apply_edits_detailed(
                doc, remaining
            )
            kept = {id(e) for e in still_applied}
            # Edits that only matched because of the removed one (an anchor it
            # added) drop out with it; name them so the row is not read as an
            # observation about a single edit.
            co_dropped = [
                j for j, e in enumerate(applied)
                if j != index and id(e) not in kept
            ]
            replayed = False
            note = ""
            without_score: Optional[float] = None
            task_rows: List[dict] = []
            try:
                without_pairs: Optional[List[Tuple[TaskRecord, ReplayResult]]]
                if not still_applied:
                    without_pairs = plan["prior_pairs"]
                    note = "scored by the replay that preceded this trial"
                elif without_doc == new_doc:
                    without_pairs = with_pairs
                    note = "document is the same without this edit"
                elif failure:
                    without_pairs = None
                    note = "not replayed: ablation stopped after a failure"
                else:
                    if not budget_spent and budget_exhausted is not None:
                        budget_spent = bool(budget_exhausted())
                        if budget_spent and ev is not None:
                            ev.log("budget", "skip", step="edit ablation",
                                   night=night)
                    if budget_spent:
                        without_pairs = None
                        note = "not replayed: token budget spent"
                    else:
                        evlog.set_phase(backend, f"gate_ablation:{which}")
                        without_pairs = replay_batch(
                            backend,
                            val_tasks,
                            without_doc if which == "skill" else plan["skill"],
                            without_doc if which == "memory" else plan["memory"],
                        )
                        replayed = True
                if without_pairs is not None:
                    task_rows = _task_deltas(
                        val_tasks, without_pairs, with_pairs,
                        gate_metric, gate_mixed_weight,
                    )
                    # Assigned last: a row whose scoring raised has no score,
                    # which is what reports it as unmeasured below.
                    h, s = aggregate_scores(without_pairs)
                    without_score = select_gate_score(
                        h, s, gate_metric, gate_mixed_weight
                    )
            except (PendingCalls, CursorBackendError, StagingError):
                # Cycle-level control flow (a paused handoff night, Cursor's
                # fail-closed path), not evidence about one edit.
                raise
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"[:300]
                note = f"ablation failed: {failure}"
                if ev is not None:
                    ev.log("gate", "edit_ablation_failed", target=which,
                           skill=skill_name, night=night,
                           trial_index=trial_index, edit_index=index,
                           error=failure)
            observed = _ablation_observed_change(
                with_score, without_score, task_rows
            )
            if observed == "unmeasured":
                # A missing or non-finite score compares nothing. Report no
                # score and no per-task direction for it, instead of a mean
                # over an incomplete slice or the fail-closed "regressed"
                # label the gate uses for the same condition.
                without_score = None
                task_rows = []
                note = note or "a validation score was missing or non-finite"
            rows.append({
                "edit_index": index,
                "target": which,
                "op": edit.op,
                "content": edit.content,
                "anchor": edit.anchor,
                "source_task_ids": list(edit.source_task_ids),
                "source_session_ids": list(edit.source_session_ids),
                "score_with": _finite_score(with_score),
                "score_without": (
                    None if without_score is None
                    else _finite_score(without_score)
                ),
                "observed_change": observed,
                "replayed": replayed,
                "note": note,
                "co_dropped": co_dropped,
                "task_changes": _ablation_task_changes(task_rows),
            })
        if ev is not None:
            ev.log("gate", "edit_ablation", target=which,
                   skill=skill_name, night=night, trial_index=trial_index,
                   n_edits=len(applied),
                   n_replays=sum(1 for row in rows if row["replayed"]),
                   rows=rows)
        return rows, budget_spent, failure

    def _run_pending_ablations() -> bool:
        """Ablate every accepted trial of this epoch, in trial order.

        Returns True when a replay was skipped because the budget was spent.
        A failed ablation is not a budget skip and is not raised: it is
        reported on its rows and in the evidence log.
        """
        budget_spent = False
        failure = ""
        for plan in pending_ablations:
            rows, budget_spent, failure = _ablate_edits(
                plan, budget_spent, failure
            )
            plan["trial"]["edit_ablation"] = rows
        return budget_spent

    def _gate_apply(doc: str, edits: List[EditRecord], which: str) -> str:
        nonlocal cand_skill, cand_memory, base_score, current_pairs
        nonlocal all_applied, all_rejected, current_train_pairs
        if ev is not None:
            ev.log("reflect", "edits_returned", target=which,
                   n_edits=len(edits), edits=_edits_payload(edits))
        if not edits:
            return doc
        new_doc, applied, unmatched = apply_edits_detailed(doc, edits)
        if unmatched:
            all_unmatched.extend(unmatched)
            if ev is not None:
                ev.log("reflect", "edits_unmatched", target=which,
                       n_edits=len(unmatched), edits=_edits_payload(unmatched))
        if not applied:
            return doc
        # gate OFF: accept greedily with NO val scoring (the daily-use path)
        if gate_off:
            all_applied.extend(applied)
            if ev is not None:
                ev.log("gate", "trial", target=which, mode="greedy",
                       accepted=True, n_edits=len(applied))
            return new_doc
        # gate ON: score the candidate on the VAL slice, keep only if it improves
        trial_skill = new_doc if which == "skill" else cand_skill
        trial_memory = new_doc if which == "memory" else cand_memory
        evlog.set_phase(backend, f"gate_trial:{which}")
        pairs = replay_batch(backend, val_tasks, trial_skill, trial_memory)
        h, s = aggregate_scores(pairs)
        cand_score = select_gate_score(h, s, gate_metric, gate_mixed_weight)
        task_deltas = _task_deltas(
            val_tasks, current_pairs, pairs, gate_metric, gate_mixed_weight
        )
        blocked_by_regression = bool(
            gate_no_regression
            and any(row["status"] == "regressed" for row in task_deltas)
        )
        trial_base_score = base_score
        improved = cand_score > base_score and not blocked_by_regression
        # Only a candidate the validation gate would accept is worth the extra
        # replay, and the check can only turn that accept into a reject.
        train_check: Optional[dict] = None
        train_cand_pairs: List[Tuple[TaskRecord, ReplayResult]] = []
        if improved and check_tasks:
            evlog.set_phase(backend, f"gate_train_check:{which}")
            train_cand_pairs = replay_batch(
                backend, check_tasks, trial_skill, trial_memory
            )
            train_check = _training_check(
                check_tasks, current_train_pairs, train_cand_pairs,
                gate_metric, gate_mixed_weight, train_margin,
            )
            if ev is not None:
                ev.log("gate", "train_check", target=which, **train_check)
            if train_check["blocked"]:
                improved = False
        blocked_by_train_check = bool(train_check and train_check["blocked"])
        trial_record = {
            "target": which,
            "baseline_score": _finite_score(trial_base_score),
            "candidate_score": _finite_score(cand_score),
            "accepted": improved,
            "blocked_by_regression": blocked_by_regression,
            "task_deltas": task_deltas,
        }
        trial_event = {}
        if train_check_on:
            # Present only when the check is enabled, so a night without it
            # writes the records it always wrote.
            trial_record["blocked_by_train_check"] = blocked_by_train_check
            trial_record["train_check"] = train_check
            trial_event["blocked_by_train_check"] = blocked_by_train_check
        gate_trials.append(trial_record)
        if ev is not None:
            ev.log("gate", "trial", target=which, mode="gated",
                   baseline_score=trial_base_score, cand_hard=h, cand_soft=s,
                   cand_score=cand_score, accepted=improved,
                   blocked_by_regression=blocked_by_regression,
                   task_deltas=task_deltas,
                   n_edits=len(applied), **trial_event)
        if improved:
            if gate_edit_ablation:
                # Bookkeeping only. The other target's document is captured
                # now because it can change before the ablation runs.
                pending_ablations.append({
                    "trial": gate_trials[-1],
                    "which": which,
                    "doc": doc,
                    "new_doc": new_doc,
                    "applied": list(applied),
                    "with_pairs": pairs,
                    "with_score": cand_score,
                    "prior_pairs": current_pairs,
                    "skill": cand_skill,
                    "memory": cand_memory,
                })
            base_score = cand_score
            current_pairs = pairs
            if train_check is not None:
                current_train_pairs = train_cand_pairs
            all_applied.extend(applied)
            return new_doc
        all_rejected.extend(applied)
        return doc

    if evolve_skill and not _budget_spent("skill edits"):
        if rollouts_k > 1:
            # multi-rollout contrastive reflection: run each train task K times
            # and distill a rule from the good-vs-bad contrast (the imagination signal).
            # Parallelize across tasks (each multi_rollout also parallelizes its K
            # attempts). This dream phase is the dominant cost; serial execution
            # times out on real backends. Cap total in-flight at the worker env.
            import os
            from concurrent.futures import ThreadPoolExecutor

            from skillopt_sleep.rollout import contrastive_reflect, multi_rollout
            try:
                _w = int(os.environ.get("SKILLOPT_SLEEP_WORKERS", "1"))
            except ValueError:
                _w = 1
            if _w > 1 and len(train_tasks) > 1:
                # split the worker budget between task-parallelism and per-task K
                task_workers = max(1, min(len(train_tasks), _w))
                per_task = max(1, _w // task_workers)
                with ThreadPoolExecutor(max_workers=task_workers) as ex:
                    sets = list(ex.map(
                        lambda t: multi_rollout(backend, t, cand_skill, cand_memory,
                                                k=rollouts_k, workers=per_task),
                        train_tasks))
            else:
                sets = [multi_rollout(backend, t, cand_skill, cand_memory,
                                      k=rollouts_k, workers=1)
                        for t in train_tasks]
            edits = contrastive_reflect(
                backend, sets, cand_skill, cand_memory,
                edit_budget=edit_budget, target="skill",
                gate_metric=gate_metric,
                gate_mixed_weight=gate_mixed_weight,
            )
            # fall back to single-shot reflect if contrast yielded nothing
            if not edits:
                edits = backend.reflect(
                    failures, successes, cand_skill, cand_memory,
                    edit_budget=edit_budget, evolve_skill=True, evolve_memory=False,
                )
                edits = attach_edit_provenance(
                    edits, [task for task, _result in failures]
                )
        else:
            edits = backend.reflect(
                failures, successes, cand_skill, cand_memory,
                edit_budget=edit_budget, evolve_skill=True, evolve_memory=False,
            )
            edits = attach_edit_provenance(
                edits, [task for task, _result in failures]
            )
        cand_skill = _gate_apply(cand_skill, edits, "skill")

    if evolve_memory and not _budget_spent("memory edits"):
        # re-evaluate failures under the (possibly improved) skill
        evlog.set_phase(backend, "train_post_skill")
        train_pairs2 = replay_batch(backend, train_tasks, cand_skill, cand_memory)
        if check_tasks:
            # The memory candidate is compared with this replay of the current
            # documents. A backend with an attempt cache (CliBackend) serves
            # it from the draws the skill's own check just made, so the two
            # are the same numbers there; a backend without one draws again,
            # and that fresh draw is the baseline.
            current_train_pairs = [
                (t, r) for (t, r) in train_pairs2 if t.origin != "dream"
            ]
        failures2 = [(t, r) for (t, r) in train_pairs2 if r.hard < 1.0]
        successes2 = [(t, r) for (t, r) in train_pairs2 if r.hard >= 1.0]
        edits_m = backend.reflect(
            failures2, successes2, cand_skill, cand_memory,
            edit_budget=edit_budget, evolve_skill=False, evolve_memory=True,
        )
        edits_m = attach_edit_provenance(
            edits_m, [task for task, _result in failures2]
        )
        cand_memory = _gate_apply(cand_memory, edits_m, "memory")

    # ── final decision ────────────────────────────────────────────────────
    if gate_off:
        # greedy mode: no val scoring at all. Keep whatever edits we applied; the
        # caller measures real quality on the test set. We report holdout_candidate
        # as 0.0 (val intentionally not computed in this variant).
        final_hard, final_soft = 0.0, 0.0
        final_score = 0.0
        accepted = bool(all_applied)
        action = "greedy_applied" if all_applied else "greedy_noop"
        base_gate_score = 0.0
    else:
        # scored on the VAL slice (the gate reference)
        if val_tasks and _budget_spent("final validation replay"):
            # Replaying is not free on every route: tool replay and failed calls
            # are not served from the response cache. current_pairs already
            # scores exactly (cand_skill, cand_memory) on val_tasks (the
            # baseline replay, or the trial of the last edit kept), so decide
            # from that complete replay instead of starting a new one.
            final_pairs = current_pairs
        else:
            evlog.set_phase(backend, "final_val")
            final_pairs = replay_batch(backend, val_tasks, cand_skill, cand_memory)
        final_hard, final_soft = aggregate_scores(final_pairs)
        final_score = select_gate_score(final_hard, final_soft, gate_metric, gate_mixed_weight)
        base_gate_score = select_gate_score(base_hard, base_soft, gate_metric, gate_mixed_weight)
        final_task_deltas = _task_deltas(
            val_tasks, base_pairs, final_pairs, gate_metric, gate_mixed_weight
        )
        final_blocked_by_regression = bool(
            gate_no_regression
            and any(row["status"] == "regressed" for row in final_task_deltas)
        )
        if _HAVE_REPO_GATE:
            gate = evaluate_gate(
                candidate_skill=cand_skill,
                cand_hard=final_hard,
                current_skill=skill,
                current_score=base_gate_score,
                best_skill=skill,
                best_score=base_gate_score,
                best_step=night - 1,
                global_step=night,
                cand_soft=final_soft,
                metric=gate_metric,
                mixed_weight=gate_mixed_weight,
            )
            action = gate.action
            accepted = (
                bool(all_applied)
                and final_score > base_gate_score
                and not final_blocked_by_regression
            )
        else:
            action = "accept" if final_score > base_gate_score else "reject"
            accepted = (
                bool(all_applied)
                and final_score > base_gate_score
                and not final_blocked_by_regression
            )
        # The gate scores documents, not edit bookkeeping: when every proposed
        # edit was dropped during the per-target trials, `all_applied` is empty
        # and nothing changed, yet the score comparison can still yield an
        # accept-flavoured action. Reporting that as "accept_new_best" while
        # `accepted` is False makes the headline contradict the outcome.
        if not accepted and action in {"accept", "accept_new_best"}:
            action = "reject"
        # The gate cannot certify an improvement it measured on the same tasks
        # the edits were derived from -- that comparison cannot detect
        # overfitting, which is exactly how a reward hack scores 1.0. Abstain
        # rather than report a verdict the evidence does not support. Edits are
        # still staged, so a human can review them.
        if accepted and holdout_leaked:
            action = "reject_unverified"
            accepted = False
        # A per-target trial can improve and tentatively apply an edit, while a
        # later fresh final replay regresses. The returned documents already
        # roll back in that case; keep the edit bookkeeping/report consistent
        # by moving those tentative edits into the rejected set as well.
        if not accepted and all_applied:
            for edit in all_applied:
                if edit not in all_rejected:
                    all_rejected.append(edit)
            all_applied = []
        final_record = {
            "target": "final",
            "baseline_score": _finite_score(base_gate_score),
            "candidate_score": _finite_score(final_score),
            "accepted": accepted,
            "blocked_by_regression": final_blocked_by_regression,
            "task_deltas": final_task_deltas,
        }
        if train_check_on:
            # The training-side check belongs to the candidate trials above.
            final_record["blocked_by_train_check"] = False
            final_record["train_check"] = None
        gate_trials.append(final_record)

    if ev is not None:
        w = max(0.0, min(1.0, float(gate_mixed_weight)))
        if gate_metric == "mixed":
            formula = (
                f"score = (1-{w})*hard + {w}*soft; "
                f"baseline = (1-{w})*{base_hard:.3f} + {w}*{base_soft:.3f} = {base_gate_score:.3f}; "
                f"candidate = (1-{w})*{final_hard:.3f} + {w}*{final_soft:.3f} = {final_score:.3f}"
            )
        else:
            formula = (
                f"score = {gate_metric}; baseline = {base_gate_score:.3f}; "
                f"candidate = {final_score:.3f}"
            )
        ev.log("gate", "decision", action=action, accepted=accepted,
               baseline_score=base_gate_score, candidate_score=final_score,
               baseline_hard=base_hard, baseline_soft=base_soft,
               candidate_hard=final_hard, candidate_soft=final_soft,
               metric=gate_metric, mixed_weight=gate_mixed_weight,
               blocked_by_regression=(
                   final_blocked_by_regression if not gate_off else False
               ),
               task_deltas=(final_task_deltas if not gate_off else []),
               formula=formula, n_applied=len(all_applied),
               n_rejected=len(all_rejected),
               n_unmatched=len(all_unmatched), night=night)

    # Read the backend's diagnostics before ablation can add calls of its own.
    reflect_raw = getattr(backend, "last_reflect_raw", "") or ""
    call_error = getattr(backend, "last_call_error", "") or ""

    # ── edit ablation (report-only, after every decision of this epoch) ───
    # A rejected epoch has no accepted edit to describe, so nothing is replayed.
    if gate_edit_ablation and accepted and pending_ablations:
        if edit_ablation_queue is not None:
            # The caller still has budget-dependent decisions to make (later
            # fan-out groups, the held-out test replay) and runs this itself.
            edit_ablation_queue.append(_run_pending_ablations)
        elif _run_pending_ablations():
            budget_skipped.append("edit ablation")

    return ConsolidationResult(
        accepted=accepted,
        gate_action=action,
        baseline_score=base_gate_score,
        candidate_score=final_score,
        new_skill=cand_skill if accepted else skill,
        new_memory=cand_memory if accepted else memory,
        applied_edits=all_applied,
        rejected_edits=all_rejected,
        unmatched_edits=all_unmatched,
        holdout_baseline=base_hard,
        holdout_candidate=final_hard,
        holdout_detail=holdout_detail,
        gate_trials=gate_trials,
        reflect_raw=reflect_raw,
        call_error=call_error,
        holdout_leaked=holdout_leaked,
        budget_skipped=budget_skipped,
    )
