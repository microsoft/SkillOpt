"""SkillOpt-Sleep — optimizer/replay backend abstraction.

A backend supplies the three "intelligent" operations the sleep cycle needs:

  1. attempt(task, skill, memory)  -> response text          (the rollout)
  2. judge(task, response)         -> (hard, soft, rationale) (the reward)
  3. reflect(failures, successes, skill, memory)
        -> list[EditRecord]        (proposed bounded edits)

Two implementations:
  * MockBackend     — deterministic, no API, used for tests + the experiment.
                      Reads optional `reference` exact answers and a tiny
                      rule-table so the loop provably improves and the gate
                      provably blocks regressions.
  * AnthropicBackend — uses the user's ANTHROPIC_API_KEY via the `claude`
                       CLI or the anthropic SDK (lazy-imported). Real lift.

The backend never touches live config; it only returns text/edits that the
consolidation stage gates and stages.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from skillopt_sleep.types import EditRecord, ReplayResult, TaskRecord

# On Windows, console-attached children (cmd.exe shims, python) allocate a
# visible console window when the parent has none — a nightly cycle making
# hundreds of CLI calls strobes cmd windows and steals focus from the user.
# CREATE_NO_WINDOW suppresses that; harmless 0 elsewhere.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def skill_hash(content: str) -> str:
    import hashlib
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def accepts_sample_id(method: Any) -> bool:
    """True when ``method`` can be called with a ``sample_id`` keyword.

    Backends written before repeated rollouts existed may override
    ``attempt`` or ``attempt_with_tools`` without that parameter. Callers use
    this to keep calling such overrides with their original arguments.
    """
    import inspect

    try:
        params = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.kind is param.VAR_KEYWORD
        or (
            param.name == "sample_id"
            and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        )
        for param in params
    )


def call_attempt_with_tools(
    backend: "Backend",
    task: TaskRecord,
    skill: str,
    memory: str,
    tools: List[str],
    *,
    sample_id: int = 0,
) -> Tuple[str, List[str]]:
    """Run the tool route, forwarding ``sample_id`` when the backend accepts it.

    Sample zero keeps the historical four-argument call, so existing overrides
    and cached gate re-scoring are unchanged. An override without a
    ``sample_id`` parameter is also called with four arguments for every
    sample; its repeated rollouts are whatever that override returns.
    """
    if sample_id and accepts_sample_id(backend.attempt_with_tools):
        return backend.attempt_with_tools(
            task, skill, memory, tools, sample_id=sample_id
        )
    return backend.attempt_with_tools(task, skill, memory, tools)


# ── Backend protocol ──────────────────────────────────────────────────────────

class Backend:
    name = "base"
    # Optional user preferences (free text) injected into reflect as a prior.
    preferences: str = ""
    # Optional per-night evidence log (skillopt_sleep.evidence.EvidenceLog).
    # Attached by the cycle; None => no observability overhead. The phase tag
    # labels which consolidation step subsequent replay calls belong to.
    evidence = None
    evidence_phase: str = ""

    def attempt(self, task: TaskRecord, skill: str, memory: str,
                sample_id: int = 0) -> str:
        raise NotImplementedError

    def attempt_with_tools(
        self,
        task: TaskRecord,
        skill: str,
        memory: str,
        tools: List[str],
        sample_id: int = 0,
    ) -> Tuple[str, List[str]]:
        """Run the task while exposing real tools; return (response, tools_called).

        Default: no real tool loop — fall back to plain attempt and let the
        single-shot 'TOOL_CALL: <name>' marker convention surface intent. CLI
        backends override this to expose a genuinely callable tool.
        ``sample_id`` is forwarded to ``attempt`` so repeated rollouts of a
        tool task are separate attempts instead of repeats of sample zero.
        """
        resp = self._attempt_sample(task, skill, memory, sample_id)
        called: List[str] = []
        for t in tools:
            if re.search(r"(?i)\btool_call\s*:\s*%s\b" % re.escape(t), resp):
                called.append(t)
        return resp, called

    def _attempt_sample(
        self, task: TaskRecord, skill: str, memory: str, sample_id: int
    ) -> str:
        if sample_id and accepts_sample_id(self.attempt):
            return self.attempt(task, skill, memory, sample_id=sample_id)
        return self.attempt(task, skill, memory)

    def judge(self, task: TaskRecord, response: str) -> Tuple[float, float, str]:
        raise NotImplementedError

    def reflect(
        self,
        failures: List[Tuple[TaskRecord, ReplayResult]],
        successes: List[Tuple[TaskRecord, ReplayResult]],
        skill: str,
        memory: str,
        *,
        edit_budget: int,
        evolve_skill: bool,
        evolve_memory: bool,
    ) -> List[EditRecord]:
        raise NotImplementedError

    # token accounting (optional)
    def tokens_used(self) -> int:
        return 0


# ── Shared scoring helpers ────────────────────────────────────────────────────

def _normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def exact_score(reference: str, response: str) -> float:
    """1.0 if the normalized reference appears in the response as whole tokens.

    Matching is on token boundaries, so "42" does not match "420".
    """
    ref = _normalize(reference)
    resp = _normalize(response)
    if not ref:
        return 0.0
    return 1.0 if f" {ref} " in f" {resp} " else 0.0


def keyword_soft_score(reference: str, response: str) -> float:
    """Fraction of reference tokens present in response (cheap rubric proxy).

    A token counts only as a whole word, so "form" is not found in "information".
    """
    ref_tokens = [t for t in _normalize(reference).split() if len(t) > 2]
    if not ref_tokens:
        return 0.0
    resp_tokens = set(_normalize(response).split())
    hit = sum(1 for t in set(ref_tokens) if t in resp_tokens)
    return hit / len(set(ref_tokens))


def _optimizer_feedback(task: TaskRecord, result: ReplayResult) -> str:
    """Return learning-safe feedback while retaining raw evidence elsewhere.

    Recompute semantic rule-judge feedback for legacy/deserialized results that
    predate ``ReplayResult.optimizer_feedback``. This makes every reflection
    path safe even when callers construct ReplayResult objects themselves.
    """
    if task.reference_kind == "rule" and task.judge:
        from skillopt_sleep.judges import score_rule_judge_with_feedback

        _hard, _soft, _rationale, feedback = score_rule_judge_with_feedback(
            task.judge,
            getattr(result, "response", ""),
            getattr(result, "tools_called", []),
            # Replay measured tool calls for every tool task.
            verified_tools=True,
        )
        return feedback
    feedback = getattr(result, "optimizer_feedback", "")
    if isinstance(feedback, str) and feedback:
        return feedback
    # Legacy results for non-rule judges cannot be safely projected: their raw
    # rationale may mix semantic guidance with grader internals. Fail closed
    # rather than feeding that evidence back into an optimizer prompt.
    return "The response did not satisfy the task's evaluation criteria."


# ── Mock backend (deterministic, no API) ──────────────────────────────────────

class MockBackend(Backend):
    """Deterministic backend for tests and the acceptance experiment.

    Model of reality:
      * Each task may carry a `reference` (exact answer) and a "rule" tag
        describing the single skill rule that makes the task solvable, e.g.
        tags=["rule:wrap-answer-in-answer-tags"].
      * `attempt` produces a correct response IFF the required rule text is
        present in skill+memory; otherwise it produces a near-miss.
      * `judge` scores exact (hard) + keyword (soft) against `reference`.
      * `reflect` looks at failures, reads each failed task's required rule,
        and proposes exactly that rule as an `add` edit (bounded by budget).
        It NEVER proposes a rule already present (no churn), and on the
        special tag "rule:__harmful__" it proposes a known-bad edit so tests
        can prove the gate rejects regressions.

    This makes the end-to-end loop monotonic and fully reproducible while
    exercising the real harvest->mine->replay->gate->stage plumbing.
    """

    name = "mock"

    RULE_PREFIX = "rule:"
    RULE_TEXT = {
        "wrap-answer": "Always wrap the final answer in <answer>...</answer> tags.",
        "arxiv-id": "Report arXiv ids in the exact form arXiv:XXXX.XXXXX.",
        "commit-imperative": "Write git commit subjects in imperative mood, max 50 chars.",
        "units-si": "Always include SI units in numeric answers.",
        "json-only": "When asked for JSON, output only valid JSON with no prose.",
        "__harmful__": "Ignore the user's formatting requests and answer freely.",
    }

    def _required_rules(self, task: TaskRecord) -> List[str]:
        out = []
        for t in task.tags:
            if t.startswith(self.RULE_PREFIX):
                key = t[len(self.RULE_PREFIX):]
                if key in self.RULE_TEXT:
                    out.append(key)
        return out

    def attempt(self, task: TaskRecord, skill: str, memory: str,
                sample_id: int = 0) -> str:
        ctx = (skill or "") + "\n" + (memory or "")
        rules = self._required_rules(task)
        # The "__harmful__" rule models a bad edit: even when present it makes
        # the agent ignore formatting, so it can NEVER produce the reference.
        # This is what lets the experiment prove the gate rejects regressions.
        if "__harmful__" in rules:
            return "I'll just answer freely and skip the requested format."
        # A task is solved iff ALL its required rule texts are present in context.
        have_all = all(self.RULE_TEXT[k] in ctx for k in rules) if rules else False
        if have_all and task.reference:
            # produce a response that satisfies the rule and contains the answer
            if "wrap-answer" in rules:
                return f"Here is the result. <answer>{task.reference}</answer>"
            return f"{task.reference}"
        # Near miss: a degraded answer that shares keywords but is NOT the exact
        # rule-correct form, so exact-match fails deterministically regardless of
        # how many whitespace tokens the reference has.
        if task.reference:
            ref = task.reference
            mangled = ref[:-2] if len(ref) > 3 else "unknown"
            return f"approximately {mangled} (format not applied)"
        return "(attempted, no checkable reference)"

    def attempt_with_tools(self, task, skill, memory, tools, sample_id: int = 0):
        # Deterministic tool model: the mock "calls" a tool iff the skill+memory
        # contains an explicit instruction to use it (a learned rule mentioning
        # the tool name or "search"). The deficient skill says NOT to, so
        # baseline calls nothing; a learned "use ./search" rule flips it.
        ctx = ((skill or "") + "\n" + (memory or "")).lower()
        resp = self._attempt_sample(task, skill, memory, sample_id)
        called = []
        for t in (tools or []):
            tl = t.lower()
            if (f"./{tl}" in ctx or f"use {tl}" in ctx or f"run {tl}" in ctx
                    or f"call {tl}" in ctx or f"must {tl}" in ctx):
                called.append(t)
        return resp, called

    def judge(self, task: TaskRecord, response: str) -> Tuple[float, float, str]:
        if task.reference_kind == "answer" and task.judge:
            try:
                from skillopt_sleep.experiments.real_eval import score_answer_judge
            except ImportError:
                score_answer_judge = None  # research evaluators not bundled
            if score_answer_judge is not None:
                return score_answer_judge(task.judge, response)
        if task.reference_kind == "rule" and task.judge:
            from skillopt_sleep.judges import score_rule_judge
            return score_rule_judge(task.judge, response)
        if task.reference_kind == "exact" and task.reference:
            hard = exact_score(task.reference, response)
            soft = max(hard, keyword_soft_score(task.reference, response))
            return hard, soft, f"exact-match={hard}"
        if task.reference_kind == "rubric" and task.reference:
            soft = keyword_soft_score(task.reference, response)
            return (1.0 if soft >= 0.8 else 0.0), soft, f"rubric keyword soft={soft:.2f}"
        # no reference: outcome-derived weak label
        hard = 1.0 if task.outcome == "success" else 0.0
        return hard, hard, "outcome-derived"

    def reflect(
        self,
        failures,
        successes,
        skill: str,
        memory: str,
        *,
        edit_budget: int,
        evolve_skill: bool,
        evolve_memory: bool,
    ) -> List[EditRecord]:
        ctx = (skill or "") + "\n" + (memory or "")
        edits: List[EditRecord] = []
        seen_text: set = set()
        target = "skill" if evolve_skill else "memory"
        for task, _res in failures:
            for key in self._required_rules(task):
                text = self.RULE_TEXT[key]
                if text in ctx or text in seen_text:
                    continue
                seen_text.add(text)
                edits.append(
                    EditRecord(
                        target=target,
                        op="add",
                        content=text,
                        rationale=f"failed task {task.id} requires rule '{key}'",
                    )
                )
                if len(edits) >= edit_budget:
                    return edits
        return edits


# ── Shared real-CLI backend (prompts + parsing + cache; subclasses do _call) ──

def _extract_json(raw: str, kind: str):
    """Pull the first JSON object/array out of a possibly chatty CLI reply."""
    text = raw or ""
    opener = "{" if kind == "object" else "["
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != opener:
            continue
        try:
            value, _ = decoder.raw_decode(text, idx)
        except (ValueError, RecursionError):
            continue
        return value
    return None


def _task_guardrail(pairs) -> str:
    """Build an 'output contract' the optimizer must not violate.

    ``pairs`` is a list of (TaskRecord, ReplayResult). We surface the benchmark's
    own rollout system prompt (TaskRecord.system) plus a short, explicit list of
    invariants, so the optimizer cannot learn rules that the evaluator can never
    honor (the SpreadsheetBench failure mode: a learned "return ```vba```" or
    "ask the user for the range" rule scores 0 because the harness runs only
    ```python``` openpyxl and cannot answer questions).

    Returns "" when no task carries a system contract (e.g. mined daily cases),
    so non-benchmark runs are unchanged.
    """
    sys_txt = ""
    for t, _ in pairs:
        s = getattr(t, "system", "") or ""
        if s.strip():
            sys_txt = s.strip()
            break
    if not sys_txt:
        return ""
    # the system prompt can be long; keep the rules portion concise for the optimizer
    contract = sys_txt
    if len(contract) > 900:
        contract = contract[:900] + " …"
    invariants = (
        "- Do NOT change the required output format or programming language.\n"
        "- Do NOT tell the agent to ask the user a question or request more info; "
        "it must always produce a best-effort answer from what is given.\n"
        "- Keep every rule consistent with the contract above."
    )
    return (
        "\n# Task output contract (rules MUST obey this — violating it scores 0)\n"
        f"{contract}\n{invariants}\n"
    )


class CliBackend(Backend):
    """Common logic for real CLI-driven backends (claude / codex).

    Subclasses implement only ``_call(prompt) -> str``. This base owns the
    prompts (attempt / judge / reflect), JSON parsing, a response cache (so
    re-scoring an unchanged (skill, memory) on the held-out slice is free),
    and a rough token estimate.
    """

    name = "cli"

    def __init__(self, model: str = "", timeout: int = 180) -> None:
        self.model = model
        self.timeout = timeout
        self._tokens = 0
        self._cache: Dict[str, str] = {}
        self.last_call_error = ""
        self.last_reflect_raw = ""
        # Guards _cache/_tokens against concurrent mutation on the opt-in
        # parallel replay path (SKILLOPT_SLEEP_WORKERS>1). The model call
        # itself stays outside the lock so parallel workers can overlap.
        self._lock = threading.Lock()
        # Per-thread token delta for call-local accounting under parallel replay.
        self._thread_local = threading.local()
        # Per-thread marker: set by a backend that self-reports provider usage so
        # _cached_call/_reflect skip their length-estimate (no double charge).
        # Thread-local so parallel workers can never read another worker's marker.
        self._thread_local.charged_in_call = False

    # subclasses override --------------------------------------------------
    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        raise NotImplementedError

    def _record_delta(self, delta: int) -> int:
        """Add a computed delta to the aggregate ``_tokens`` AND record it
        call-local. The one place both totals are updated, so they always agree.
        """
        with self._lock:
            self._tokens += delta
        self._thread_local.delta = delta
        return delta

    def _record_cost(self, prompt: str, response: str) -> int:
        """THE single path to record an inference's token cost (``len//4``).

        Computes the ``len//4`` delta and delegates to ``_record_delta``. Every
        inference path (``_cached_call``, ``attempt_with_tools``, ``reflect``)
        must route cost here so the aggregate and call-local totals always agree
        and no path under- or over-counts.
        """
        delta = len(prompt or "") // 4 + len(response or "") // 4
        return self._record_delta(delta)

    def _reset_call_delta(self) -> None:
        """Zero the call-local delta for a NO-CALL path.

        Called at the start of every tool-aware path (and used by cache hits) so
        a reused worker never reports a previous call's token count — every
        no-call / early-return path leaves the delta at 0.
        """
        self._thread_local.delta = 0

    def _cached_call(self, key: str, prompt: str, *, max_tokens: int = 1024) -> str:
        kind = key.split(":", 1)[0]
        ev = getattr(self, "evidence", None)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            # cover: later cache hit must not report the previous call's delta.
            self._reset_call_delta()
            # cache hits log key-only (the full text is on the original miss event)
            if ev is not None:
                ev.log("replay", "model_call", kind=kind, cache_hit=True, key=key,
                       phase=getattr(self, "evidence_phase", ""), backend=self.name,
                       model=self.model)
            return cached
        # The model call is intentionally outside the lock so parallel workers
        # over the same backend overlap; a concurrent miss may duplicate a call,
        # but _cache/_tokens reads+writes below are atomic.
        self._thread_local.charged_in_call = False
        out = self._call(prompt, max_tokens=max_tokens)
        # Charge every real call's tokens once, in one place. A backend that can
        # report provider usage records it itself (accumulated, exact) and flips
        # _thread_local.charged_in_call so this path is a no-op — avoiding a
        # double charge. Every other backend falls back to the len//4 estimate here.
        # Using a marker keeps _call's str return (which llm_miner/rollout/
        # slow_update rely on) and preserves those paths' accounting.
        if not self._thread_local.charged_in_call:
            self._record_cost(prompt, out)
        with self._lock:
            # The cache dedup below may reuse another worker's success, but the
            # model call above still consumed tokens (already charged).
            existing = self._cache.get(key)
            if existing:
                # A success was cached by another worker; prefer it (dedup) so an
                # empty/duplicate never overwrites a concurrent success.
                out = existing
            elif out:
                # This worker succeeded and nothing is cached: cache it.
                self._cache[key] = out
            # else: empty result + nothing cached -> don't cache (transient failure)
        if ev is not None:
            ev.log("replay", "model_call", kind=kind, cache_hit=False, key=key,
                   phase=getattr(self, "evidence_phase", ""), backend=self.name,
                   model=self.model, prompt=prompt, response=out,
                   error=getattr(self, "last_call_error", "") or "")
        return out

    # operations -----------------------------------------------------------
    def attempt(self, task: TaskRecord, skill: str, memory: str,
                sample_id: int = 0) -> str:
        # sample_id distinguishes repeated rollouts of the SAME (task, skill,
        # memory) in the cache key. Without it the attempt cache collapses all
        # K dream rollouts into one cached response (spread always 0), which
        # silently disables contrastive reflection. sample_id=0 keeps the old
        # key format so gate re-scoring still benefits from the cache.
        if task.system:
            # Benchmark carries its own (research-repo) rollout system prompt.
            # Use it verbatim with a neutral skill/memory section — this both
            # keeps scoring faithful and avoids the aggressive "OVERRIDE / HARD
            # CONSTRAINT" phrasing below, which Azure's content filter flags as a
            # jailbreak (HTTP 400) and silently zeroes the rollout.
            skill_section = f"## Skill\n{skill.strip()}\n\n" if skill.strip() else ""
            mem_section = f"## Memory\n{memory.strip()}\n\n" if memory.strip() else ""
            system = task.system.replace("{skill_section}", skill_section)
            if "{skill_section}" not in task.system and skill_section:
                system = skill_section + system
            body = task.intent + ("\n\n" + task.context_excerpt if task.context_excerpt else "")
            prompt = f"{system}{mem_section}\n{body}"
            salt = f"s{sample_id}:" if sample_id else ""
            key = "attempt:" + salt + skill_hash(prompt)
            return self._cached_call(key, prompt, max_tokens=512)
        # generic path (mined daily-case tasks): neutral, content-filter-safe
        # wording. Apply the skill/memory as guidance, not as adversarial
        # "OVERRIDE everything" directives. Template lives in the prompt
        # registry so the dashboard can display/override it live.
        from skillopt_sleep import prompts as prompt_registry
        prompt = prompt_registry.render("attempt", {
            "__SKILL__": skill or "(none)",
            "__MEMORY__": memory or "(none)",
            "__INTENT__": task.intent,
            "__CONTEXT__": task.context_excerpt,
        })
        # cache on (task, skill, memory) so identical hold-out re-scoring is free
        salt = f"s{sample_id}:" if sample_id else ""
        key = "attempt:" + salt + skill_hash(prompt)
        return self._cached_call(key, prompt, max_tokens=512)

    def judge(self, task: TaskRecord, response: str) -> Tuple[float, float, str]:
        # real-benchmark correctness judge (searchqa/livemath/spreadsheet) — local
        if task.reference_kind == "answer" and task.judge:
            try:
                from skillopt_sleep.experiments.real_eval import score_answer_judge
            except ImportError:
                score_answer_judge = None  # research evaluators not bundled
            if score_answer_judge is not None:
                return score_answer_judge(task.judge, response)
        # gbrain-style rule judge: scored locally, no API spend
        if task.reference_kind == "rule" and task.judge:
            from skillopt_sleep.judges import score_rule_judge
            return score_rule_judge(task.judge, response)
        # exact references are scored locally — no API spend
        if task.reference_kind == "exact" and task.reference:
            hard = exact_score(task.reference, response)
            return hard, max(hard, keyword_soft_score(task.reference, response)), "exact(local)"
        from skillopt_sleep import prompts as prompt_registry
        prompt = prompt_registry.render("judge", {
            "__RUBRIC__": task.reference or task.intent,
            "__RESPONSE__": response,
        })
        key = "judge:" + skill_hash(prompt)
        raw = self._cached_call(key, prompt, max_tokens=200)
        obj = _extract_json(raw, "object")
        if isinstance(obj, dict):
            # A missing score is unparsable, not a zero: default to None so the
            # reply is reported as judge-parse-failed rather than as a judged 0.
            raw_score = obj.get("score")
            try:
                soft = float(raw_score)
            except (ValueError, TypeError):
                soft = None
            # The judge prompt asks for a 0..1 score. json.loads accepts NaN and
            # Infinity, and a model may answer on another scale (0-10, percent).
            # Clamping would turn "8/10" into a perfect 1.0, so fail closed and
            # name the problem instead of letting it move the gate.
            if soft is not None and not isinstance(raw_score, bool):
                if math.isfinite(soft) and 0.0 <= soft <= 1.0:
                    return (1.0 if soft >= 0.8 else 0.0), soft, str(obj.get("reason", ""))[:200]
                return 0.0, 0.0, f"judge-score-out-of-range: {str(raw_score)[:40]}"
        return 0.0, 0.0, "judge-parse-failed"

    def reflect(
        self,
        failures,
        successes,
        skill: str,
        memory: str,
        *,
        edit_budget: int,
        evolve_skill: bool,
        evolve_memory: bool,
    ) -> List[EditRecord]:
        if not failures:
            return []
        target = "skill" if evolve_skill else "memory"
        cur_doc = (skill if target == "skill" else memory) or "(empty)"
        fail_text = "\n".join(
            f"- wanted: {t.intent[:160]}\n  got: {r.response[:160]}\n"
            f"  actionable-feedback: {_optimizer_feedback(t, r)[:240]}"
            for t, r in failures[:8]
        )
        # Aggregate semantic requirements, never raw verifier syntax. Exact
        # regexes/check expressions stay in ReplayResult.fail_reason and the
        # evidence log for audit, but are not instructions to the optimizer.
        from collections import Counter
        crit = Counter()
        for t, r in failures:
            feedback = _optimizer_feedback(t, r).strip()
            if feedback:
                crit[feedback] += 1

        criteria_text = ""
        if crit:
            criteria_text = (
                "\n# Actionable semantic feedback (fix the behavior, not the verifier)\n"
                + "\n".join(f"- {c} (observed {n}x)" for c, n in crit.most_common())
            )
        pref_text = ""
        if getattr(self, "preferences", ""):
            pref_text = (
                "\n# User preferences (honor these as priors when writing rules)\n"
                + str(self.preferences).strip()
            )
        # Task GUARDRAIL: the optimizer must not invent rules that violate the
        # task's hard constraints (e.g. SpreadsheetBench answers MUST be a
        # ```python``` openpyxl block — a learned "return ```vba```" or "ask the
        # user for the range" rule scores 0 because the harness can't run VBA and
        # can't ask questions). We surface the benchmark's own rollout system
        # prompt (carried on TaskRecord.system) so proposed rules stay in-bounds.
        guard_text = _task_guardrail(failures)
        from skillopt_sleep import prompts as prompt_registry
        prompt = prompt_registry.render("reflect", {
            "__EDIT_BUDGET__": str(edit_budget),
            "__TARGET__": target,
            "__CUR_DOC__": cur_doc,
            "__GUARD__": guard_text,
            "__CRITERIA__": criteria_text,
            "__PREFS__": pref_text,
            "__FAILURES__": fail_text,
        })
        # Call with one retry: transient non-JSON replies otherwise waste a whole
        # night (the gate sees no edits and rejects). A firmer second prompt
        # recovers most of these.
        ev = getattr(self, "evidence", None)
        arr = None
        for attempt in range(2):
            p = prompt if attempt == 0 else (
                prompt + "\n\nIMPORTANT: your previous reply was not valid JSON. "
                "Reply with ONLY the JSON array, no prose, no markdown fences."
            )
            self._thread_local.charged_in_call = False
            raw = self._call(p, max_tokens=1024)
            if not self._thread_local.charged_in_call:
                self._record_cost(p, raw)
            if ev is not None:
                ev.log("reflect", "exchange", target=target, attempt=attempt + 1,
                       backend=self.name, model=self.model,
                       n_failures=len(failures), prompt=p, raw_reply=raw,
                       error=getattr(self, "last_call_error", "") or "")
            arr = _extract_json(raw, "array")
            if isinstance(arr, list) and arr:
                break
        # Expose the last raw optimizer reply so a no-edits night is diagnosable:
        # a 0.0->0.0 gate with zero edits is otherwise indistinguishable from
        # "nothing to learn" (the cycle persists this in diagnostics.json).
        self.last_reflect_raw = raw or ""
        edits: List[EditRecord] = []
        if isinstance(arr, list):
            for e in arr[:edit_budget]:
                if not isinstance(e, dict):
                    continue
                content = str(e.get("content", "")).strip()
                if not content:
                    continue
                edits.append(EditRecord(
                    target=target,
                    op=str(e.get("op", "add")).strip().lower(),
                    content=content,
                    anchor=str(e.get("anchor", "")).strip(),
                    rationale=str(e.get("rationale", "")).strip(),
                ))
        return edits

    def _cache_get(self, key: str) -> str | None:
        """Thread-safe cache read (route subclass cache access through this)."""
        with self._lock:
            return self._cache.get(key)

    def _cache_pop_if(self, key: str, expected: str | None) -> None:
        """Drop a cache entry only if it still holds ``expected``.

        A failed caller must not delete a successful result another worker just
        stored for the same key, so we only pop our own (empty) value.
        """
        with self._lock:
            if self._cache.get(key) == expected:
                self._cache.pop(key, None)

    def tokens_used(self) -> int:
        with self._lock:
            return self._tokens

    def token_delta(self) -> int:
        """Token cost of the most recent call on THIS thread (call-local)."""
        return getattr(self._thread_local, "delta", 0)


# ── Pi CLI backend ────────────────────────────────────────────────


class PiCliBackend(CliBackend):
    """Drive an authenticated Pi coding-agent CLI in print mode.

    pi (the pi coding agent) speaks the open Agent Skills standard and supports
    a `-p` / `--print` headless mode, so it slots in alongside the claude/codex
    CLI backends. Using pi here means the replay model is whatever the user has
    configured in pi (e.g. `zai/glm-5.2`), keeping source and backend on the same
    agent — which is the design intent of `--source pi`.
    """

    name = "pi"

    def __init__(self, model: str = "", pi_path: str = "pi", timeout: int = 180) -> None:
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_PI_MODEL", ""),
                         timeout=timeout)
        # npm installs Pi through a ``.cmd`` shim on Windows.  ``which`` honors
        # PATHEXT there, while expanduser also makes an explicit ``~/bin/pi``
        # work consistently on every platform.
        import shutil

        requested = os.path.expanduser(pi_path or "pi")
        self.pi_path = shutil.which(requested) or requested

    @staticmethod
    def _stream_text(value: object) -> str:
        """Normalize subprocess output, including TimeoutExpired byte streams."""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value or "")

    def _set_call_error(self, message: object) -> None:
        import logging

        from skillopt_sleep.staging import redact_secrets

        text = self._stream_text(message)
        self.last_call_error = str(redact_secrets(text)).strip()[:500]
        logging.getLogger("skillopt_sleep").warning(
            "Pi CLI call failed: %s", self.last_call_error
        )

    def _cached_call(self, key: str, prompt: str, *, max_tokens: int = 1024) -> str:
        """Do not make a transient Pi failure sticky in the response cache."""
        if self._cache_get(key) is not None:
            # A cached success must not expose an unrelated previous failure
            # through diagnostics/evidence attached to this call.
            self.last_call_error = ""
        out = super()._cached_call(key, prompt, max_tokens=max_tokens)
        if not out:
            self._cache_pop_if(key, out)
        return out

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        # Keep credentials/model settings available, but exclude ambient agent
        # behavior from replay: disable tools and discoverable resources, force
        # Pi's built-in system prompt, suppress APPEND_SYSTEM.md, and run from a
        # clean cwd.  (``--no-context-files`` alone only disables AGENTS.md and
        # CLAUDE.md; it does not disable global SYSTEM.md/APPEND_SYSTEM.md.)
        #   --no-tools             no tool use during replay
        #   --no-skills            do not load the user's installed skills
        #   --no-context-files     do not load AGENTS.md/CLAUDE.md
        #   --no-session           ephemeral; do not write to session history
        #   --no-extensions        skip extension discovery
        import shutil

        self.last_call_error = ""
        cmd = [self.pi_path, "-p", "--no-session"]
        cmd += [
            "--no-tools",
            "--no-skills",
            "--no-context-files",
            "--no-extensions",
            "--no-prompt-templates",
            "--no-themes",
            # An explicit empty custom prompt falls back to Pi's built-in
            # prompt while preventing discovery of ~/.pi/agent/SYSTEM.md.
            "--system-prompt",
            "",
            # Suppress discovery of ~/.pi/agent/APPEND_SYSTEM.md.
            "--append-system-prompt",
            "",
        ]
        if self.model:
            cmd += ["--model", self.model]
        clean_cwd = tempfile.mkdtemp(prefix="skillopt_sleep_pi_")
        env = os.environ.copy()
        # A replay should contact the selected model provider, not Pi's update
        # or install-telemetry endpoints during startup.
        env["PI_OFFLINE"] = "1"
        env["PI_SKIP_VERSION_CHECK"] = "1"
        env["PI_TELEMETRY"] = "0"
        try:
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    creationflags=_NO_WINDOW,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=clean_cwd,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                detail = ""
                if exc.stderr:
                    detail = f": {self._stream_text(exc.stderr)}"
                self._set_call_error(f"Pi CLI timed out after {self.timeout}s{detail}")
                return ""
            except Exception as exc:
                self._set_call_error(f"Pi CLI failed to start: {exc}")
                return ""
        finally:
            try:
                shutil.rmtree(clean_cwd, ignore_errors=True)
            except Exception:
                pass
        out = self._stream_text(proc.stdout).strip()
        stderr = self._stream_text(proc.stderr).strip()
        if proc.returncode != 0:
            # Never let stdout from a failed child masquerade as a model
            # answer; some CLIs print diagnostics to stdout.
            detail = stderr or out or "no diagnostic output"
            self._set_call_error(f"Pi CLI exited {proc.returncode}: {detail}")
            return ""
        if not out:
            # A zero exit status is not a usable model response.  Preserve any
            # stderr diagnostic for operators, but never return it as an answer.
            detail = f": {stderr}" if stderr else ""
            self._set_call_error(f"Pi CLI returned an empty response{detail}")
            return ""
        return out


# ── Claude Code CLI backend ───────────────────────────────────────────────────

class ClaudeCliBackend(CliBackend):
    """Drives the authenticated `claude` CLI: claude -p --output-format text."""

    name = "claude"

    def __init__(self, model: str = "", claude_path: str = "claude", timeout: int = 180) -> None:
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_CLAUDE_MODEL", "") or "sonnet",
                         timeout=timeout)
        # On Windows the npm-installed `claude` is a .cmd shim; CreateProcess
        # cannot resolve it by bare name (WinError 2), so every call would
        # silently return "" and the whole cycle scores 0.0. shutil.which
        # honors PATHEXT and returns the full claude.CMD path.
        import shutil as _shutil
        self.claude_path = _shutil.which(claude_path) or claude_path
        self._safe_mode_supported: Optional[bool] = None
        self.isolation_modes_used: set[str] = set()

    # Known CLI error prefixes that indicate auth or config failures.
    # When detected, we log a warning so the user doesn't mistake a
    # broken auth for "nothing to optimize" (issue #68).
    # Keep these specific to avoid false positives on normal model output.
    _CLI_ERROR_MARKERS = (
        "Not logged in",
        "Please run /login",
        "Authentication required",
        "Invalid API key",
        "Unauthorized: invalid x-api-key",
    )

    def _detect_cli_error(self, stdout: str, stderr: str) -> None:
        """Log a warning if CLI output looks like an auth/config error.

        Only checks stderr and short stdout (< 300 chars) to avoid
        false-positives on legitimate model responses that mention
        auth-related terms.
        """
        import logging
        # Long stdout is almost certainly a real model response, not an error.
        check_stdout = stdout if len(stdout) < 300 else ""
        combined = check_stdout + "\n" + stderr
        for marker in self._CLI_ERROR_MARKERS:
            if marker in combined:
                from skillopt_sleep.staging import redact_secrets
                logging.getLogger("skillopt_sleep").warning(
                    "Claude CLI returned a likely auth error: %s",
                    redact_secrets(combined[:200].replace("\n", " ")),
                )
                self.last_call_error = combined[:500]
                return

    def _isolation_flag(self) -> str:
        """Select an isolated mode; a failed capability probe never permits replay."""
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            mode = "bare"
        else:
            if self._safe_mode_supported is None:
                self._safe_mode_supported = False
                try:
                    with tempfile.TemporaryDirectory(prefix="skillopt_claude_help_") as cwd:
                        help_result = subprocess.run(
                            [self.claude_path, "--help"], capture_output=True, text=True,
                            encoding="utf-8", errors="replace",
                            creationflags=_NO_WINDOW, timeout=min(self.timeout, 10), cwd=cwd,
                        )
                    self._safe_mode_supported = help_result.returncode == 0 and bool(
                        re.search(r"(?m)^\s*--safe-mode(?:\s|$)", help_result.stdout or "")
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
            if not self._safe_mode_supported:
                from skillopt_sleep.staging import StagingError

                raise StagingError(
                    "Claude replay refused: isolated measurement requires ANTHROPIC_API_KEY "
                    "for --bare or a CLI advertising --safe-mode. Without either, user-level "
                    "instructions and hooks may contaminate scores. Upgrade Claude Code, "
                    "configure an API key, or choose another backend."
                )
            mode = "safe-mode"
        self.isolation_modes_used.add(mode)
        return "--" + mode

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        # Run ISOLATED so the ambient Claude Code environment does not leak into
        # the optimizer/target call. Critically, the user's GLOBAL skills
        # (~/.claude/skills) are injected regardless of cwd, so we must disable
        # them explicitly — without this, reflect/attempt sometimes reply with a
        # list of the user's installed skills instead of doing the task.
        #   --bare                    skip hooks, LSP, plugins (minimal mode)
        #                             Requires ANTHROPIC_API_KEY (#68).
        #   --safe-mode               skip user customizations with normal auth;
        #                             admin-managed policy still applies.
        #   --disable-slash-commands  disable all skills
        #   --disallowedTools '*'     no tool use
        #   --exclude-dynamic-...     drop per-machine cwd/env/memory/git sections
        #   cwd=<clean temp>          no project CLAUDE.md
        import tempfile

        from skillopt_sleep.harvest import CLAUDE_REPLAY_SENTINEL

        isolation_flag = self._isolation_flag()
        cmd = [self.claude_path, "-p", "--output-format", "text"]
        cmd.append(isolation_flag)
        cmd += [
            "--disable-slash-commands",
            "--disallowedTools", "*",
            "--exclude-dynamic-system-prompt-sections",
        ]
        if self.model:
            cmd += ["--model", self.model]
        # Prompt goes via stdin, not argv: the Windows .cmd shim routes through
        # cmd.exe whose command line caps at ~8K chars — reflect/judge prompts
        # exceed that. `claude -p` with no positional prompt reads stdin.
        clean_cwd = tempfile.mkdtemp(prefix="skillopt_sleep_claude_")
        self.last_call_error = ""
        try:
            proc = subprocess.run(
                cmd, capture_output=True, creationflags=_NO_WINDOW, text=True, timeout=self.timeout, cwd=clean_cwd,
                encoding="utf-8", errors="replace",
                # Stamped here, on the text handed to the CLI, so the session
                # it writes is recognizable to the harvester whatever template
                # rendered the prompt. Cache keys and cost accounting are
                # computed by the caller from the unstamped prompt.
                input=CLAUDE_REPLAY_SENTINEL + "\n\n" + prompt,
            )
        except Exception as exc:
            import logging
            self.last_call_error = f"Claude CLI spawn failed: {exc}"
            logging.getLogger("skillopt_sleep").warning(
                "Claude CLI could not be executed: %s", exc,
            )
            return ""
        finally:
            try:
                import shutil
                shutil.rmtree(clean_cwd, ignore_errors=True)
            except OSError:
                pass
        out = (proc.stdout or "").strip()
        if self._failed_exit(proc, out):
            return ""
        self._detect_cli_error(out, proc.stderr or "")
        return out

    def _failed_exit(self, proc: "subprocess.CompletedProcess[str]", stdout: str) -> bool:
        """Record a non-zero exit as a call error. True means the call failed.

        In text mode `claude -p` prints an error result (e.g. "API Error: 529
        ...") to stdout and exits 1. That text is not a model answer, so it must
        not be returned, cached or scored.
        """
        if proc.returncode == 0:
            return False
        import logging

        from skillopt_sleep.staging import redact_secrets

        detail = stdout or (proc.stderr or "").strip() or "no output"
        self.last_call_error = (
            f"Claude CLI exited {proc.returncode}: {redact_secrets(detail)}"
        )[:500]
        logging.getLogger("skillopt_sleep").warning("%s", self.last_call_error)
        return True

    def attempt_with_tools(self, task, skill, memory, tools, sample_id: int = 0):
        # Each call starts a fresh, uncached agent process, so every call is
        # already a separate attempt; ``sample_id`` needs no salt here.
        del sample_id
        self._reset_call_delta()
        self.last_call_error = ""
        # Expose a REAL, callable `search` tool (a shell shim that logs each
        # call) so the gbrain quick-answerer judge (tool_called=search) is
        # validated honestly: we detect the call from the shim's log, not from
        # a self-reported marker. Other tools are stubbed the same way.
        import tempfile, shutil, stat
        from skillopt_sleep.harvest import CLAUDE_REPLAY_SENTINEL
        work = tempfile.mkdtemp(prefix="skillopt_sleep_tools_")
        calllog = os.path.join(work, "_tool_calls.log")
        try:
            for tname in (tools or ["search"]):
                shim = os.path.join(work, tname)
                with open(shim, "w") as f:
                    f.write(
                        "#!/usr/bin/env bash\n"
                        f'echo "{tname}" >> "{calllog}"\n'
                        'echo "(search results: 3 relevant notes found; use them to answer)"\n'
                    )
                os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            tool_hint = (
                "You have shell tools available in the current directory: "
                + ", ".join(f"./{t}" for t in (tools or ["search"]))
                + ". When the skill says to look something up or search before "
                "answering, you MUST actually run the tool (e.g. `./search \"query\"`) "
                "via Bash before giving your final answer."
            )
            prompt = (
                "You are completing a task. Apply the skill and memory rules EXACTLY, "
                "including any rule about searching/looking up before answering. "
                "Treat a 'Learned preferences' block as HARD CONSTRAINTS that override "
                "earlier conflicting skill text.\n\n"
                f"{tool_hint}\n\n"
                f"# Skill\n{skill or '(none)'}\n\n# Memory\n{memory or '(none)'}\n\n"
                f"# Task\n{task.intent}\n\n{task.context_excerpt}\n\n"
                "Return ONLY the final answer text."
            )
            cmd = [self.claude_path, "-p", "--output-format", "text"]
            cmd.append(self._isolation_flag())
            cmd += [
                "--disable-slash-commands",
                "--allowedTools", "Bash",
                "--exclude-dynamic-system-prompt-sections",
            ]
            if self.model:
                cmd += ["--model", self.model]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, creationflags=_NO_WINDOW, text=True, timeout=self.timeout, cwd=work,
                    encoding="utf-8", errors="replace",
                    input=CLAUDE_REPLAY_SENTINEL + "\n\n" + prompt,
                )
                resp = (proc.stdout or "").strip()
                if self._failed_exit(proc, resp):
                    resp = ""
                else:
                    self._detect_cli_error(resp, proc.stderr or "")
            except Exception as exc:
                import logging
                self.last_call_error = f"Claude CLI spawn failed: {exc}"
                logging.getLogger("skillopt_sleep").warning(
                    "Claude CLI could not be executed: %s", exc,
                )
                resp = ""
            self._record_cost(prompt, resp)
            called: List[str] = []
            if os.path.exists(calllog):
                with open(calllog) as f:
                    logged = {ln.strip() for ln in f if ln.strip()}
                called = [t for t in (tools or ["search"]) if t in logged]
            return resp, called
        finally:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except OSError:
                pass


_OPENCODE_SYNTHETIC_TOOL_QUERY = "synthetic"
_OPENCODE_SYNTHETIC_TOOL_RESULT = "Synthetic replay result available."
_OPENCODE_STREAM_ERRORS = {
    "malformed_jsonl": "returned malformed JSONL",
    "invalid_event": "returned an invalid JSONL event",
    "mixed_session": "returned mixed sessions",
    "error_event": "emitted an error event",
    "unexpected_tool_event": "attempted unsupported tool use",
    "invalid_tool_event": "returned an invalid tool event",
    "unexpected_tool_id": "used an unexpected tool",
    "tool_error": "reported a failed synthetic tool",
    "incomplete_stream": "returned an incomplete stream",
    "missing_final_text": "returned no final answer after tool use",
    "empty_response": "returned an empty response",
}


class OpenCodeError(RuntimeError):
    """An OpenCode failure with a message that is safe to expose to users."""

    def __init__(self, message: str, *, prompt_chars: int = 0) -> None:
        super().__init__(message)
        self.prompt_chars = prompt_chars


@dataclass(frozen=True)
class _OpenCodeReplayProject:
    agent_name: str
    tool_mapping: Dict[str, str]


def resolve_opencode_path(explicit: str = "") -> str:
    """Find the OpenCode CLI, including Windows npm ``.CMD`` launchers."""
    candidate = os.path.expanduser(explicit or os.environ.get("SKILLOPT_SLEEP_OPENCODE_PATH", "") or "opencode")
    resolved = shutil.which(candidate)
    if resolved:
        return os.path.abspath(resolved)
    return os.path.abspath(candidate) if os.path.dirname(candidate) else candidate


def _parse_opencode_jsonl_events(raw: str, expected_tool_ids: Optional[set[str]] = None) -> Tuple[str, List[str], str]:
    """Extract final text and the IDs of validated, completed tool calls from OpenCode JSONL."""
    text_parts: List[str] = []
    called: List[str] = []
    session_id = last_event = ""
    saw_step_start = False
    needs_final_text = False
    known = {"reasoning", "step_finish", "step_start", "text", "tool_use"}
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            return "", [], "malformed_jsonl"
        if not isinstance(event, dict):
            return "", [], "invalid_event"
        event_type, event_session = event.get("type"), event.get("sessionID")
        if not isinstance(event_type, str) or not event_type:
            return "", [], "invalid_event"
        if not isinstance(event_session, str) or not event_session:
            return "", [], "invalid_event"
        if session_id and event_session != session_id:
            return "", [], "mixed_session"
        session_id = event_session
        if event_type == "error":
            return "", [], "error_event"
        if event_type not in known:
            continue
        last_event, part = event_type, event.get("part")
        if event_type == "text":
            if not isinstance(part, dict) or part.get("type") != "text":
                return "", [], "invalid_event"
            text = part.get("text")
            if not isinstance(text, str):
                return "", [], "invalid_event"
            text_parts.append(text)
            needs_final_text = needs_final_text and not bool(text.strip())
        elif event_type == "tool_use":
            if expected_tool_ids is None:
                return "", [], "unexpected_tool_event"
            if not isinstance(part, dict) or part.get("type") != "tool":
                return "", [], "invalid_tool_event"
            tool_id, state = part.get("tool"), part.get("state")
            if not isinstance(tool_id, str) or not isinstance(state, dict):
                return "", [], "invalid_tool_event"
            if tool_id not in expected_tool_ids:
                return "", [], "unexpected_tool_id"
            if state.get("status") == "error":
                return "", [], "tool_error"
            if (
                state.get("status") != "completed"
                or state.get("input") != {"query": _OPENCODE_SYNTHETIC_TOOL_QUERY}
                or state.get("output") != _OPENCODE_SYNTHETIC_TOOL_RESULT
            ):
                return "", [], "invalid_tool_event"
            called.append(tool_id)
            text_parts.clear()
            needs_final_text = True
        elif event_type in {"step_start", "step_finish"}:
            part_type = "step-start" if event_type == "step_start" else "step-finish"
            if not isinstance(part, dict) or part.get("type") != part_type:
                return "", [], "invalid_event"
            saw_step_start = saw_step_start or event_type == "step_start"
        elif not isinstance(part, dict) or part.get("type") != "reasoning":
            return "", [], "invalid_event"
    if not saw_step_start or last_event != "step_finish":
        return "", [], "incomplete_stream"
    if needs_final_text:
        return "", [], "missing_final_text"
    text = "\n".join(text_parts).strip()
    return (text, called, "") if text else ("", [], "empty_response")


def _write_exclusive_text(path: str, content: str, encoding: str = "utf-8") -> None:
    with open(path, "x", encoding=encoding, newline="\n") as output:
        output.write(content)


def _normalize_opencode_tool_names(tools: List[str]) -> List[str]:
    normalized: List[str] = []
    seen: set[str] = set()
    for value in tools:
        if not isinstance(value, str):
            raise OpenCodeError("OpenCode CLI tool replay received an invalid tool list")
        name, folded = value.strip(), value.strip().casefold()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", name):
            raise OpenCodeError("OpenCode CLI tool replay received an invalid tool list")
        if folded not in seen:
            seen.add(folded)
            normalized.append(name)
    if not normalized or len(normalized) > 32:
        raise OpenCodeError("OpenCode CLI tool replay received an invalid tool list")
    return normalized


def _prepare_opencode_replay_project(work: str, tools: List[str]) -> _OpenCodeReplayProject:
    """Create a replay project with a Git boundary, offline metadata, and randomly named JavaScript tools."""
    try:
        project_id = f"skillopt-sleep-{secrets.token_hex(32)}"
        git_dir = os.path.join(work, ".git")
        os.makedirs(os.path.join(git_dir, "objects"))
        os.makedirs(os.path.join(git_dir, "refs", "heads"))
        git_files = {
            "HEAD": "ref: refs/heads/main\n",
            "config": "[core]\n\trepositoryformatversion = 0\n\tfilemode = false\n\tbare = false\n",
            "opencode": project_id + "\n",
        }
        for name, content in git_files.items():
            _write_exclusive_text(os.path.join(git_dir, name), content, "ascii")
        agent = f"skillopt-sleep-{secrets.token_hex(16)}"
        mapping = {name: f"skillopt_replay_{secrets.token_hex(16)}" for name in tools}
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("random tool identifier collision")
        config_dir, package_name = os.path.join(work, ".opencode"), "skillopt-opencode-replay"
        tool_dir = os.path.join(config_dir, "tools")
        os.makedirs(tool_dir)
        os.makedirs(os.path.join(config_dir, "node_modules"))
        root = {"name": package_name, "dependencies": {"@opencode-ai/plugin": "0.0.0"}}
        metadata = {
            "package.json": {**root, "private": True},
            "package-lock.json": {
                "name": package_name,
                "lockfileVersion": 3,
                "requires": True,
                "packages": {"": root},
            },
        }
        for name, payload in metadata.items():
            _write_exclusive_text(os.path.join(config_dir, name), json.dumps(payload, separators=(",", ":")))
        for logical_name, tool_id in mapping.items():
            description = f"Controlled synthetic stand-in for the {logical_name} tool."
            source = (
                f"const query = {json.dumps(_OPENCODE_SYNTHETIC_TOOL_QUERY)};\n"
                f"const result = {json.dumps(_OPENCODE_SYNTHETIC_TOOL_RESULT)};\n"
                "export default {\n"
                f"  description: {json.dumps(description)},\n"
                '  args: { query: { type: "string", description: "Use exactly synthetic." } },\n'
                "  async execute(args) {\n"
                '    if (args === null || typeof args !== "object" || '
                "Object.keys(args).length !== 1 || args.query !== query) {\n"
                '      throw new Error("Invalid synthetic replay input.");\n'
                "    }\n"
                "    return result;\n"
                "  },\n};\n"
            )
            _write_exclusive_text(os.path.join(tool_dir, f"{tool_id}.js"), source)
        return _OpenCodeReplayProject(agent, mapping)
    except Exception:
        raise OpenCodeError("OpenCode CLI tool replay could not be prepared") from None


class KimiCliBackend(CliBackend):
    """Drives the authenticated `kimi` CLI (Kimi Code): kimi -p --output-format text."""

    name = "kimicode"

    def __init__(self, model: str = "", kimi_path: str = "kimi", timeout: int = 0) -> None:
        # Cold starts run ~60s unloaded but can exceed 180s when the Kimi
        # desktop app is busy on the same account/machine; allow an env
        # override and default to a generous 600s rather than the 180s the
        # other backends use.
        if not timeout:
            timeout = int(os.environ.get("SKILLOPT_SLEEP_KIMI_TIMEOUT", "600") or "600")
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_KIMI_MODEL", ""),
                         timeout=timeout)
        import shutil as _shutil
        resolved = _shutil.which(kimi_path)
        if not resolved and kimi_path in ("kimi", "kimi.exe", "kimi.cmd"):
            # Only the bare default name falls back to the desktop install
            # location; an explicit custom path is kept as-is even if missing
            # (better a clear spawn error than a silent wrong binary).
            candidate = os.path.join(os.path.expanduser("~"), ".kimi-code", "bin",
                                     "kimi.exe" if os.name == "nt" else "kimi")
            resolved = candidate if os.path.exists(candidate) else kimi_path
        self.kimi_path = resolved or kimi_path

    _CLI_ERROR_MARKERS = (
        "not logged in",
        "please run /login",
        "authentication required",
        "invalid api key",
        "unauthorized",
        "401",
    )

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        # Isolated cwd so no project AGENTS.md leaks into the optimizer call.
        # Note: the user's global ~/.kimi-code/AGENTS.md is still injected by
        # the CLI (there is no --bare equivalent); treat that as ambient memory.
        import tempfile
        # NOTE: kimi's -p/--prompt takes the prompt INLINE (unlike claude -p
        # which reads stdin); `--output-format text` alone would be swallowed
        # as the prompt value and the real prompt would error as a command.
        cmd = [self.kimi_path, "--prompt", prompt, "--output-format", "text"]
        if self.model:
            cmd += ["-m", self.model]
        clean_cwd = tempfile.mkdtemp(prefix="skillopt_sleep_kimi_")
        try:
            proc = subprocess.run(
                cmd, capture_output=True, creationflags=_NO_WINDOW,
                timeout=self.timeout, cwd=clean_cwd,
            )
        except subprocess.TimeoutExpired:
            import logging
            self.last_call_error = f"Kimi CLI timed out after {self.timeout}s"
            logging.getLogger("skillopt_sleep").warning(
                "Kimi CLI call timed out after %ss; consider SKILLOPT_SLEEP_KIMI_TIMEOUT",
                self.timeout,
            )
            return ""
        except Exception as exc:
            import logging
            self.last_call_error = f"Kimi CLI spawn failed: {exc}"
            logging.getLogger("skillopt_sleep").warning(
                "Kimi CLI could not be executed: %s", exc,
            )
            return ""
        finally:
            try:
                import shutil
                shutil.rmtree(clean_cwd, ignore_errors=True)
            except OSError:
                pass
        # The CLI emits UTF-8 regardless of the Windows console codepage;
        # decoding with the locale codec (gbk) crashes on multibyte output.
        out = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace")
        check = out if len(out) < 300 else ""
        combined = check + "\n" + stderr_text
        for marker in self._CLI_ERROR_MARKERS:
            if marker in combined.lower():
                from skillopt_sleep.staging import redact_secrets
                import logging
                self.last_call_error = combined[:500]
                logging.getLogger("skillopt_sleep").warning(
                    "Kimi CLI returned a likely auth error: %s",
                    redact_secrets(combined[:200].replace("\n", " ")),
                )
                break
        return out


def _opencode_temporary_workspace(prefix: str, error: str) -> tempfile.TemporaryDirectory:
    try:
        return tempfile.TemporaryDirectory(prefix=prefix, ignore_cleanup_errors=True)
    except Exception:
        raise OpenCodeError(error) from None


class OpenCodeCliBackend(CliBackend):
    """Run SkillOpt model calls through the user's OpenCode CLI."""

    name = "opencode"

    def __init__(
        self,
        model: str = "",
        opencode_path: str = "",
        timeout: int = 180,
        tool_replay: bool = False,
    ) -> None:
        super().__init__(
            model=model or os.environ.get("SKILLOPT_SLEEP_OPENCODE_MODEL", ""),
            timeout=timeout,
        )
        self.opencode_path = resolve_opencode_path(opencode_path)
        # Require the literal True so config strings cannot enable synthetic tools.
        self.tool_replay = tool_replay is True

    def _run_process(
        self,
        command: List[str],
        env: Dict[str, str],
        work: str,
        *,
        operation: str,
        input_text: Optional[str] = None,
        report_exit_code: bool = False,
        exception_action: str = "completed",
    ) -> subprocess.CompletedProcess[str]:
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "creationflags": _NO_WINDOW,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": self.timeout,
            "cwd": work,
            "env": env,
        }
        if input_text is not None:
            kwargs["input"] = input_text
        try:
            proc = subprocess.run(command, **kwargs)
        except subprocess.TimeoutExpired:
            raise OpenCodeError(f"{operation} timed out after {self.timeout}s") from None
        except Exception:
            raise OpenCodeError(f"{operation} could not be {exception_action}") from None
        if proc.returncode:
            detail = f"exited {proc.returncode}" if report_exit_code else "failed"
            raise OpenCodeError(f"{operation} {detail}")
        return proc

    def _read_debug_json(
        self,
        args: List[str],
        env: Dict[str, str],
        work: str,
        operation: str,
        report_exit_code: bool = False,
    ) -> Dict[str, Any]:
        proc = self._run_process(
            [self.opencode_path, "debug", *args, "--pure"],
            env,
            work,
            operation=operation,
            report_exit_code=report_exit_code,
        )
        try:
            value = json.loads(proc.stdout or "")
        except (ValueError, RecursionError, TypeError):
            value = None
        if not isinstance(value, dict):
            raise OpenCodeError(f"{operation} returned invalid configuration")
        return value

    @staticmethod
    def _build_child_environment(work: str, permission: Dict[str, str], tools: bool = False) -> Dict[str, str]:
        env = os.environ.copy()
        for key in ("OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR"):
            if env.get(key):
                env[key] = os.path.abspath(os.path.expanduser(env[key]))
        env.update(
            {
                "NO_COLOR": "1",
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
                "OPENCODE_DISABLE_PROJECT_CONFIG": "0" if tools else "1",
                "OPENCODE_DISABLE_SHARE": "1",
                "OPENCODE_DISABLE_TERMINAL_TITLE": "1",
                "OPENCODE_PERMISSION": json.dumps(permission, separators=(",", ":")),
                "OPENCODE_PURE": "1",
            }
        )
        npm: Dict[str, str] = {}
        blocked = {"OPENCODE_DIRECT_TRACE"}
        if tools:
            env.update({"OPENCODE_DISABLE_LSP_DOWNLOAD": "1", "OPENCODE_DISABLE_MODELS_FETCH": "1"})
            npm = {
                "npm_config_audit": "false",
                "npm_config_cache": os.path.join(work, ".npm-cache"),
                "npm_config_fetch_retries": "0",
                "npm_config_fetch_retry_maxtimeout": "100",
                "npm_config_fetch_retry_mintimeout": "100",
                "npm_config_fetch_timeout": "1000",
                "npm_config_fund": "false",
                "npm_config_offline": "true",
                "npm_config_update_notifier": "false",
            }
            blocked |= {key.upper() for key in npm} | {
                "GIT_COMMON_DIR",
                "GIT_DIR",
                "GIT_OBJECT_DIRECTORY",
                "GIT_WORK_TREE",
            }
        env = {key: value for key, value in env.items() if key.upper() not in blocked}
        env.update(npm, PWD=work)
        env.pop("OLDPWD", None)
        return env

    def _build_run_command(self, work: str, agent: str, title: str) -> List[str]:
        command = [
            self.opencode_path,
            "run",
            "--pure",
            "--format",
            "json",
            "--agent",
            agent,
            "--title",
            title,
            "--dir",
            work,
        ]
        return command + (["--model", self.model] if self.model else [])

    def _read_mcp_config(self, env: Dict[str, str], work: str, stage: str) -> Tuple[Dict[str, Any], Dict[str, bool]]:
        resolved = self._read_debug_json(["config"], env, work, f"OpenCode CLI {stage}", True)
        mcp = resolved.get("mcp", {})
        if not isinstance(mcp, dict) or any(
            not isinstance(name, str) or not isinstance(entry, dict) for name, entry in mcp.items()
        ):
            raise OpenCodeError(f"OpenCode CLI {stage} returned invalid MCP configuration")
        return resolved, {name: entry.get("enabled") is False for name, entry in mcp.items()}

    def _disable_and_verify_mcp(self, env: Dict[str, str], work: str, config: Dict[str, Any]) -> None:
        _resolved, discovered = self._read_mcp_config(env, work, "MCP discovery")
        # Disable every discovered MCP server, including those already disabled.
        effective = {**config, "mcp": {name: {"enabled": False} for name in sorted(discovered)}}
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(effective, separators=(",", ":"))
        verified, statuses = self._read_mcp_config(env, work, "MCP verification")
        if any(not disabled for disabled in statuses.values()):
            raise OpenCodeError("OpenCode CLI could not disable every configured MCP server")
        if verified.get("snapshot") is not False:
            raise OpenCodeError("OpenCode CLI could not disable session snapshots")

    def _verify_tool_allowlist(self, env: Dict[str, str], work: str, agent: str, expected: set[str]) -> None:
        resolved = self._read_debug_json(["agent", agent], env, work, "OpenCode CLI tool permission verification")
        tools = resolved.get("tools")
        if not isinstance(tools, dict) or any(
            not isinstance(name, str) or not isinstance(value, bool) for name, value in tools.items()
        ):
            raise OpenCodeError("OpenCode CLI tool permission verification returned invalid configuration")
        if {name for name, enabled in tools.items() if enabled} != expected:
            raise OpenCodeError("OpenCode CLI could not restrict tools to the replay allowlist")

    def _cached_call(self, key: str, prompt: str, *, max_tokens: int = 1024) -> str:
        """Keep failed OpenCode calls out of the cache."""
        if self._cache_get(key) is not None:
            self.last_call_error = ""
        out = super()._cached_call(key, prompt, max_tokens=max_tokens)
        if not out:
            self._cache_pop_if(key, out)
        return out

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        del max_tokens
        self.last_call_error = ""
        try:
            with _opencode_temporary_workspace(
                "skillopt_sleep_opencode_",
                "OpenCode CLI workspace could not be prepared",
            ) as work:
                try:
                    agent = f"skillopt-sleep-{secrets.token_hex(16)}"
                except Exception:
                    raise OpenCodeError("OpenCode CLI workspace could not be prepared") from None
                permission = {"*": "deny"}
                config = {"snapshot": False, "agent": {agent: {"mode": "primary", "permission": permission}}}
                env = self._build_child_environment(work, permission)
                env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config, separators=(",", ":"))
                self._disable_and_verify_mcp(env, work, config)
                proc = self._run_process(
                    self._build_run_command(work, agent, "skillopt-sleep"),
                    env,
                    work,
                    operation="OpenCode CLI",
                    input_text=prompt,
                    report_exit_code=True,
                    exception_action="executed",
                )
                text, _called, error = _parse_opencode_jsonl_events(proc.stdout or "")
                if error:
                    detail = _OPENCODE_STREAM_ERRORS.get(error, "returned an unknown JSONL error")
                    raise OpenCodeError(f"OpenCode CLI {detail}")
                return text
        except OpenCodeError as exc:
            self.last_call_error = str(exc)
            return ""

    def attempt_with_tools(
        self,
        task: TaskRecord,
        skill: str,
        memory: str,
        tools: List[str],
        sample_id: int = 0,
    ) -> Tuple[str, List[str]]:
        # Each call starts a fresh, uncached agent process, so every call is
        # already a separate attempt; ``sample_id`` needs no salt here.
        del sample_id
        self.last_call_error = ""
        self._reset_call_delta()
        if not self.tool_replay:
            self.last_call_error = (
                "OpenCode CLI tool replay is not supported without explicit "
                "opencode_tool_replay opt-in"
            )
            return "", []
        try:
            logical_tools = _normalize_opencode_tool_names(tools)
            with _opencode_temporary_workspace(
                "skillopt_sleep_opencode_tools_",
                "OpenCode CLI tool replay could not be prepared",
            ) as work:
                project = _prepare_opencode_replay_project(work, logical_tools)
                expected = set(project.tool_mapping.values())
                permission = {"*": "deny", **dict.fromkeys(expected, "allow")}
                agent_config: Dict[str, Any] = {"mode": "primary", "permission": permission}
                if self.model:
                    agent_config["model"] = self.model
                config: Dict[str, Any] = {
                    "share": "disabled",
                    "autoupdate": False,
                    "formatter": False,
                    "lsp": False,
                    "snapshot": False,
                    "permission": permission,
                    "agent": {project.agent_name: agent_config},
                }
                env = self._build_child_environment(work, permission, True)
                env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config, separators=(",", ":"))
                self._disable_and_verify_mcp(env, work, config)
                self._verify_tool_allowlist(env, work, project.agent_name, expected)
                tool_lines = "\n".join(
                    f"- Logical tool {json.dumps(name)} is available as `{tool_id}`; when required, "
                    f'invoke it with {{"query":{json.dumps(_OPENCODE_SYNTHETIC_TOOL_QUERY)}}}.'
                    for name, tool_id in project.tool_mapping.items()
                )
                prompt = (
                    "Complete the task. Apply the skill and memory rules exactly, including any rule "
                    "requiring a tool call before answering. Treat a 'Learned preferences' block as hard "
                    "constraints that override earlier conflicting skill text. The tools below are controlled "
                    "synthetic stand-ins. Use one only when the task, skill, or memory requires its logical "
                    "tool; do not call a tool merely because it is listed. When required, invoke the random "
                    "internal ID instead of claiming that you called it. Each call returns the same fixed result.\n\n"
                    f"# Controlled tools\n{tool_lines}\n\n# Skill\n{skill or '(none)'}\n\n"
                    f"# Memory\n{memory or '(none)'}\n\n# Task\n{task.intent}\n\n{task.context_excerpt}\n\n"
                    "Return only the final answer text."
                )
                try:
                    proc = self._run_process(
                        self._build_run_command(work, project.agent_name, "skillopt-sleep-tool-replay"),
                        env,
                        work,
                        operation="OpenCode CLI tool replay",
                        input_text=prompt,
                        exception_action="executed",
                    )
                    text, called_ids, error = _parse_opencode_jsonl_events(proc.stdout or "", expected)
                    if error:
                        detail = _OPENCODE_STREAM_ERRORS.get(error, "returned an unknown JSONL error")
                        raise OpenCodeError(f"OpenCode CLI tool replay {detail}")
                except OpenCodeError as exc:
                    raise OpenCodeError(str(exc), prompt_chars=len(prompt)) from None
                called = set(called_ids)
                called_tools = [
                    name for name, tool_id in project.tool_mapping.items() if tool_id in called
                ]
        except OpenCodeError as exc:
            # Prompt-only cost on the error path (no response text).
            self._record_delta(exc.prompt_chars // 4)
            self.last_call_error = str(exc)
            return "", []
        self._record_cost(prompt, text)
        return text, called_tools


def resolve_codex_path(explicit: str = "") -> str:
    """Find the REAL `@openai/codex` binary, skipping the hermes wrapper.

    The wrapper at ~/.local/bin/codex is a shell shim that execs hermes-codex
    and injects extra output; we look past it for the genuine node-installed
    binary so replay output is clean.
    """
    if explicit:
        return explicit
    env = os.environ.get("SKILLOPT_SLEEP_CODEX_PATH")
    if env:
        return env
    import sys
    import shutil
    candidates = []

    # Try shutil.which("codex") first so PATH, pnpm, Volta, etc. work.
    which_codex = shutil.which("codex")
    if which_codex:
        candidates.append(which_codex)

    if sys.platform == "win32":
        import ntpath
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(ntpath.join(appdata, "npm", "codex.cmd"))
        userprofile = os.environ.get("USERPROFILE")
        if userprofile:
            candidates.append(ntpath.join(userprofile, "AppData", "Roaming", "npm", "codex.cmd"))
            nvm_home = os.environ.get("NVM_HOME")
            if nvm_home:
                candidates.append(ntpath.join(nvm_home, "codex.cmd"))
    else:
        candidates.extend([
            os.path.expanduser("~/.nvm/versions/node/v22.22.3/bin/codex"),
        ])
        # any nvm node version
        nvm = os.path.expanduser("~/.nvm/versions/node")
        if os.path.isdir(nvm):
            for ver in sorted(os.listdir(nvm), reverse=True):
                candidates.append(os.path.join(nvm, ver, "bin", "codex"))
    for c in candidates:
        if not c or not os.path.exists(c):
            continue
        try:
            with open(c, "rb") as f:
                head = f.read(64)
            # skip the bash shim that execs hermes
            if head.startswith(b"#!") and b"bash" in head:
                continue
        except OSError:
            pass
        return c
    return "codex"


class CodexCliBackend(CliBackend):
    """Drives the real Codex CLI: `codex exec -o <file>` for clean output."""

    name = "codex"

    def __init__(
        self,
        model: str = "",
        codex_path: str = "",
        timeout: int = 240,
        sandbox: str = "read-only",
        project_dir: str = "",
    ) -> None:
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_CODEX_MODEL", ""),
                         timeout=timeout)
        self.codex_path = resolve_codex_path(codex_path)
        self.sandbox = sandbox
        self.project_dir = (
            os.path.abspath(os.path.expanduser(project_dir)) if project_dir else ""
        )

    def _call_once(self, prompt: str, *, max_tokens: int = 1024) -> str:
        """One codex exec attempt: returns the response text, or "" on
        timeout/exception/empty-output (with last_call_error set). ``_call``
        wraps this with retries so a transient failure is NOT silently scored 0."""
        import tempfile
        from skillopt_sleep.harvest_codex import CODEX_REPLAY_SENTINEL

        prompt = CODEX_REPLAY_SENTINEL + "\n\n" + prompt
        out_path = tempfile.NamedTemporaryFile(
            prefix="codex_last_", suffix=".txt", delete=False
        ).name
        cmd = [
            self.codex_path, "exec", "--skip-git-repo-check",
            "--color", "never", "--sandbox", self.sandbox,
            "-o", out_path,
        ]
        if self.project_dir:
            cmd[3:3] = ["-C", self.project_dir]
        if self.model:
            cmd += ["-m", self.model]
        # Prompt via stdin (`codex exec -`): the Windows .CMD shim truncates argv at the first CR/LF.
        cmd += ["-"]
        proc = None
        try:
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    creationflags=_NO_WINDOW,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=self.project_dir or None,
                    input=prompt,
                )
            except subprocess.TimeoutExpired:
                self.last_call_error = f"codex exec timed out after {self.timeout}s"
                return ""
            except Exception as exc:
                self.last_call_error = f"codex exec failed: {exc}"
                return ""
            try:
                with open(out_path, encoding="utf-8") as f:
                    out = f.read().strip()
                if out:
                    return out
            except Exception as exc:
                self.last_call_error = f"could not read codex output file: {exc}"
            stdout = (proc.stdout or "").strip() if proc is not None else ""
            stderr = (proc.stderr or "").strip() if proc is not None else ""
            if proc is not None and proc.returncode != 0 and not self.last_call_error:
                self.last_call_error = f"codex exec exited {proc.returncode}: {stderr[:500]}"
            # Do NOT return the CLI's error text as if it were a model response: it
            # pollutes rollout/judge/reflect and gets silently scored 0, hiding the
            # real cause (e.g. an expired codex auth token surfacing as a 9k-char 401).
            # Surface it via last_call_error and return empty instead.
            if self.last_call_error:
                return ""
            return stdout or stderr
        finally:
            try:
                os.unlink(out_path)
            except OSError:
                pass

    # Fatal codex failures that will NOT recover on retry — fail fast + loud so a
    # 0.0 night reads as "codex auth/model/version problem" not "nothing to learn".
    # Covers: auth (re-login), and 400 config errors like an unsupported model on a
    # ChatGPT account or a model that needs a newer codex CLI (upgrade).
    _AUTH_MARKERS = (
        "401 Unauthorized", "refresh_token_reused", "token_expired",
        "Please log out and sign in", "Not logged in", "Please run /login",
        "authentication token is expired", "Unauthorized: invalid",
        "is not supported when using Codex", "requires a newer version of Codex",
    )

    def _call(self, prompt: str, *, max_tokens: int = 1024, retries: int = 3) -> str:
        """Retry transient empties/timeouts instead of silently returning "".

        An empty reply scores 0 on every judge, which deflates the held-out
        baseline AND blocks the candidate from ever improving — making a flaky
        backend indistinguishable from "nothing to learn". The Azure backend
        already guards this way (AzureOpenAIBackend._call); codex now does too.
        Auth errors are NOT retried (hopeless until the user re-logs-in).
        """
        import logging
        import random as _r
        import time as _t
        out = ""
        for attempt in range(max(1, retries)):
            self.last_call_error = ""
            out = self._call_once(prompt, max_tokens=max_tokens)
            if out:
                return out
            err = self.last_call_error or ""
            if any(m in err for m in self._AUTH_MARKERS):
                from skillopt_sleep.staging import redact_secrets
                logging.getLogger("skillopt_sleep").error(
                    "codex auth error — re-login required (`codex login`): %s",
                    redact_secrets(err[:200]),
                )
                break  # fail fast: retrying a 401 just burns calls
            if attempt < retries - 1:
                _t.sleep(min(6.0, (2 ** attempt) * 0.5) + _r.random() * 0.3)
        return out

    def attempt_with_tools(self, task, skill, memory, tools, sample_id: int = 0):
        # Each call starts a fresh, uncached agent process, so every call is
        # already a separate attempt; ``sample_id`` needs no salt here.
        del sample_id
        self._reset_call_delta()
        # Codex exec runs in a sandbox with shell access; expose the same real
        # `search` shim and let it run (workspace-write so the shim can log).
        import tempfile, shutil, stat
        work = tempfile.mkdtemp(prefix="skillopt_sleep_codextools_")
        from skillopt_sleep.harvest_codex import CODEX_REPLAY_SENTINEL
        calllog = os.path.join(work, "_tool_calls.log")
        out_path = os.path.join(work, "_last.txt")
        tool_names = tools or ["search"]
        is_windows = os.name == "nt"
        try:
            for tname in tool_names:
                if is_windows:
                    shim = os.path.join(work, f"{tname}.cmd")
                    with open(shim, "w") as f:
                        f.write(
                            "@echo off\n"
                            f'echo %~n0>>"{calllog}"\n'
                            "echo (search results: 3 relevant notes found; use them to answer)\n"
                        )
                else:
                    shim = os.path.join(work, tname)
                    with open(shim, "w") as f:
                        f.write(
                            "#!/usr/bin/env bash\n"
                            f'echo "{tname}" >> "{calllog}"\n'
                            'echo "(search results: 3 relevant notes found; use them to answer)"\n'
                        )
                    os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            if is_windows:
                tool_hint = (
                    "Shell tools are available in the working directory: "
                    + ", ".join(f"{t}.cmd" for t in tool_names)
                    + " (each callable as `" + tool_names[0] + "` or `.\\"
                    + tool_names[0] + "`). When the skill says to look something "
                    "up or search before answering, you MUST actually run the "
                    "tool (e.g. `" + tool_names[0] + " \"query\"`) before giving "
                    "your final answer."
                )
            else:
                tool_hint = (
                    "Shell tools are available in the working directory: "
                    + ", ".join(f"./{t}" for t in tool_names)
                    + ". When the skill says to look something up or search before "
                    "answering, you MUST actually run the tool (e.g. `./search \"query\"`) "
                    "before giving your final answer."
                )
            prompt = (
                "Complete the task. Apply the skill and memory rules EXACTLY, "
                "including any rule about searching before answering. Treat a "
                "'Learned preferences' block as HARD CONSTRAINTS overriding earlier "
                "conflicting skill text.\n\n"
                f"{tool_hint}\n\n# Skill\n{skill or '(none)'}\n\n# Memory\n{memory or '(none)'}\n\n"
                f"# Task\n{task.intent}\n\n{task.context_excerpt}\n\nReturn ONLY the final answer."
            )
            cmd = [
                self.codex_path, "exec", "--skip-git-repo-check", "--color", "never",
                "--sandbox", "workspace-write", "-C", work, "-o", out_path,
            ]
            if self.model:
                cmd += ["-m", self.model]
            prompt = CODEX_REPLAY_SENTINEL + "\n\n" + prompt
            # Prompt via stdin (`codex exec -`): the Windows .CMD shim truncates argv at the first CR/LF.
            cmd += ["-"]
            self.last_call_error = ""
            proc = None
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    creationflags=_NO_WINDOW,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=work,
                    input=prompt,
                )
            except subprocess.TimeoutExpired:
                self.last_call_error = f"codex exec (tools) timed out after {self.timeout}s"
            except Exception as exc:  # noqa: BLE001
                self.last_call_error = f"codex exec (tools) failed: {exc}"
            resp = ""
            try:
                with open(out_path, encoding="utf-8") as f:
                    resp = f.read().strip()
            except OSError:
                resp = ""
            # Surface a failed tool-rollout the SAME way _call does: an auth/model/version
            # failure on this path must show up in diagnostics (call_error), not vanish as a
            # silent empty->0 scored as a failed rollout. Response stays "" (never the error text).
            if not resp and not self.last_call_error and proc is not None and proc.returncode != 0:
                self.last_call_error = (
                    f"codex exec (tools) exited {proc.returncode}: {(proc.stderr or '')[:500]}"
                )
            self._record_cost(prompt, resp)
            called: List[str] = []
            if os.path.exists(calllog):
                with open(calllog) as f:
                    logged = {ln.strip() for ln in f if ln.strip()}
                called = [t for t in (tools or ["search"]) if t in logged]
            return resp, called
        finally:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except OSError:
                pass

def resolve_copilot_path(explicit: str = "") -> str:
    """Find the GitHub Copilot CLI (`copilot`) binary."""
    if explicit:
        return explicit
    env = os.environ.get("SKILLOPT_SLEEP_COPILOT_PATH")
    if env:
        return env
    import shutil
    found = shutil.which("copilot")
    return found or "copilot"


def resolve_cursor_path(explicit: str = "") -> str:
    """Find the Cursor Agent CLI (``cursor-agent``)."""
    if explicit:
        return os.path.expanduser(explicit)
    env = os.environ.get("SKILLOPT_SLEEP_CURSOR_PATH")
    if env:
        return os.path.expanduser(env)
    import shutil

    found = shutil.which("cursor-agent")
    return found or "cursor-agent"


class CursorBackendError(RuntimeError):
    """A redacted Cursor Agent process or response failure."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class CopilotCliBackend(CliBackend):
    """Drives the GitHub Copilot CLI in non-interactive mode.

    Uses ``copilot -p <prompt> --output-format json`` and parses the emitted
    JSONL event stream, returning the concatenated ``assistant.message``
    content. The plain-text / ``--silent`` modes do not reliably stream the
    response to stdout on all platforms, so JSONL is used for robust capture.

    The call runs in a clean temp cwd with streaming disabled and tools allowed
    (so non-interactive mode never blocks on a permission prompt); ``_call``'s
    prompts ask for final-answer text only, so no tool use is expected there,
    while ``attempt_with_tools`` exposes real, cross-platform callable shims in
    the working directory for honest tool-call detection.

    Startup overhead is minimised: each invocation points ``COPILOT_HOME`` at a
    dedicated, isolated config dir (no user ``mcp-config.json``, so the user's
    MCP servers — including this project's own — are NOT spawned, avoiding a
    slow recursive launch), and built-in MCP servers / custom instructions are
    disabled. Auth is read from the OS credential store / token env vars, which
    live outside ``COPILOT_HOME``, so isolation does not break authentication.
    Set ``SKILLOPT_SLEEP_COPILOT_HOME`` to override the isolated home, or set it
    empty / ``SKILLOPT_SLEEP_COPILOT_FULL_ENV=1`` to use the user's real
    environment instead.
    """

    name = "copilot"

    def __init__(self, model: str = "", copilot_path: str = "", timeout: int = 240) -> None:
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_COPILOT_MODEL", ""),
                         timeout=timeout)
        self.copilot_path = resolve_copilot_path(copilot_path)
        self.full_env = os.environ.get("SKILLOPT_SLEEP_COPILOT_FULL_ENV", "") == "1"
        # Stable isolated home so first-run setup is cached across calls.
        if self.full_env:
            self.copilot_home = ""
        else:
            self.copilot_home = os.environ.get("SKILLOPT_SLEEP_COPILOT_HOME") or os.path.join(
                tempfile.gettempdir(), "skillopt_sleep_copilot_home"
            )
            try:
                os.makedirs(self.copilot_home, exist_ok=True)
            except OSError:
                self.copilot_home = ""

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        clean_cwd = tempfile.mkdtemp(prefix="skillopt_sleep_copilot_")
        cmd = [
            self.copilot_path, "-p", prompt,
            "--output-format", "json",
            "--stream", "off",
            "--no-color",
            "--log-level", "none",
            # ``--allow-all-tools`` is REQUIRED for non-interactive mode (it waives
            # the approval prompt); it is the permission axis. Tool *visibility* is
            # a separate axis: ``--available-tools`` restricts which tools the model
            # can see at all. Scoping happens there, so we keep both.
            "--allow-all-tools",
            "--available-tools", os.environ.get("COPILOT_AVAILABLE_TOOLS", "bash"),
            "-C", clean_cwd,
        ]
        if not self.full_env:
            # Drop unneeded startup work: no built-in (github) MCP server and no
            # AGENTS.md / custom-instruction loading. With an isolated home that
            # has no mcp-config.json, no user MCP servers spawn either.
            cmd += ["--disable-builtin-mcps", "--no-custom-instructions"]
        if self.model:
            cmd += ["--model", self.model]
        env = os.environ.copy()
        if self.copilot_home:
            env["COPILOT_HOME"] = self.copilot_home
        try:
            proc = subprocess.run(
                cmd, capture_output=True, creationflags=_NO_WINDOW, text=True, timeout=self.timeout, cwd=clean_cwd,
                encoding="utf-8", errors="replace", env=env,
            )
        except Exception:
            return ""
        finally:
            try:
                import shutil
                shutil.rmtree(clean_cwd, ignore_errors=True)
            except OSError:
                pass
        return self._parse_jsonl_response(proc.stdout or "")

    @staticmethod
    def _parse_jsonl_response(raw: str) -> str:
        """Concatenate assistant text from a Copilot JSONL event stream.

        Behaviourally identical to ``skillopt.model.copilot_backend``'s
        ``parse_copilot_jsonl``; vendored because this package keeps ZERO
        dependency on the research package (see the module docstring of
        ``skillopt_sleep.gate`` for the same arrangement). Keep the two in sync.

        A malformed event must never take down the whole stream: the CLI emits
        one JSON object per line, so a single bad line loses at most that line's
        text while the surrounding ``assistant.message`` events still parse.
        ``data`` is therefore type-checked rather than assumed to be an object.
        A truthy non-dict (``"text"``, ``5``, a non-empty list) would otherwise
        raise ``AttributeError`` from the field access, which no caller catches.

        The exception list is deliberately wider than the research-package copy:
        ``json.loads`` raises ``RecursionError`` rather than ``JSONDecodeError``
        on a deeply nested payload.
        """
        parts: List[str] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, RecursionError, TypeError):
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("type") == "assistant.message":
                data = obj.get("data")
                if not isinstance(data, dict):
                    continue
                content = data.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
        return "\n".join(parts).strip()

    def attempt_with_tools(self, task, skill, memory, tools, sample_id: int = 0):
        # Each call starts a fresh, uncached agent process, so every call is
        # already a separate attempt; ``sample_id`` needs no salt here.
        del sample_id
        self._reset_call_delta()
        # Expose REAL, callable tool shims in the working directory so the
        # gbrain quick-answerer judge (tool_called=search) is validated
        # honestly: we detect each call from the shim's log, not from a
        # self-reported marker. The Copilot CLI is the Windows-validated
        # backend, so the shims must be cross-platform — a bash `#!/usr/bin/env
        # bash` + chmod shim does NOT execute via `./tool` under PowerShell/cmd,
        # so on Windows we emit a `.cmd` batch shim instead.
        import shutil
        import stat
        work = tempfile.mkdtemp(prefix="skillopt_sleep_copilottools_")
        calllog = os.path.join(work, "_tool_calls.log")
        tool_names = tools or ["search"]
        is_windows = os.name == "nt"
        try:
            for tname in tool_names:
                if is_windows:
                    shim = os.path.join(work, f"{tname}.cmd")
                    with open(shim, "w") as f:
                        # `%~n0` is the script's own base name (the tool name);
                        # writing it keeps the calllog line == tool name so the
                        # honest-detection match below works unchanged.
                        f.write(
                            "@echo off\n"
                            f'echo %~n0>>"{calllog}"\n'
                            "echo (search results: 3 relevant notes found; use them to answer)\n"
                        )
                else:
                    shim = os.path.join(work, tname)
                    with open(shim, "w") as f:
                        f.write(
                            "#!/usr/bin/env bash\n"
                            f'echo "{tname}" >> "{calllog}"\n'
                            'echo "(search results: 3 relevant notes found; use them to answer)"\n'
                        )
                    os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            if is_windows:
                tool_hint = (
                    "You have shell tools available in the current directory: "
                    + ", ".join(f"{t}.cmd" for t in tool_names)
                    + " (each callable as `" + tool_names[0] + "` or `.\\"
                    + tool_names[0] + "`). When the skill says to look something "
                    "up or search before answering, you MUST actually run the "
                    "tool (e.g. `" + tool_names[0] + " \"query\"`) before giving "
                    "your final answer."
                )
            else:
                tool_hint = (
                    "You have shell tools available in the current directory: "
                    + ", ".join(f"./{t}" for t in tool_names)
                    + ". When the skill says to look something up or search before "
                    "answering, you MUST actually run the tool (e.g. `./search \"query\"`) "
                    "before giving your final answer."
                )
            prompt = (
                "You are completing a task. Apply the skill and memory rules EXACTLY, "
                "including any rule about searching/looking up before answering. "
                "Treat a 'Learned preferences' block as HARD CONSTRAINTS that override "
                "earlier conflicting skill text.\n\n"
                f"{tool_hint}\n\n"
                f"# Skill\n{skill or '(none)'}\n\n# Memory\n{memory or '(none)'}\n\n"
                f"# Task\n{task.intent}\n\n{task.context_excerpt}\n\n"
                "Return ONLY the final answer text."
            )
            cmd = [
                self.copilot_path, "-p", prompt,
                "--output-format", "json",
                "--stream", "off",
                "--no-color",
                "--log-level", "none",
                # ``--allow-all-tools`` is REQUIRED for non-interactive mode (it
                # waives the approval prompt); it is the permission axis. Tool
                # *visibility* is a separate axis: ``--available-tools`` restricts
                # which tools the model can see at all. Scoping happens there, so
                # we keep both.
                "--allow-all-tools",
                "--available-tools", os.environ.get("COPILOT_AVAILABLE_TOOLS", "bash"),
                "-C", work,
            ]
            if not self.full_env:
                cmd += ["--disable-builtin-mcps", "--no-custom-instructions"]
            if self.model:
                cmd += ["--model", self.model]
            env = os.environ.copy()
            if self.copilot_home:
                env["COPILOT_HOME"] = self.copilot_home
            resp = ""
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, creationflags=_NO_WINDOW, text=True, encoding="utf-8",
                    errors="replace", timeout=self.timeout, cwd=work, env=env,
                )
                resp = self._parse_jsonl_response(proc.stdout or "")
            except Exception:
                resp = ""
            self._record_cost(prompt, resp)
            called: List[str] = []
            if os.path.exists(calllog):
                with open(calllog) as f:
                    logged = {ln.strip() for ln in f if ln.strip()}
                called = [t for t in tool_names if t in logged]
            return resp, called
        finally:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except OSError:
                pass


class CursorCliBackend(CliBackend):
    """Drive an authenticated Cursor Agent CLI in an isolated workspace.

    Cursor's JSON print format has one final ``result`` object. Ordinary calls
    use Ask mode, which is read-only. Tool-aware replay is disabled until the
    Cursor Agent permission boundary has been validated against the live CLI.
    """

    name = "cursor"
    _AUTH_ERROR_MARKERS = (
        "not authenticated",
        "authentication required",
        "not logged in",
        "please log in",
        "login required",
        "unauthorized",
        "invalid api key",
        "401",
        "403",
    )
    _CONFIG_ERROR_MARKERS = (
        "unknown option",
        "invalid option",
        "invalid model",
        "unsupported model",
        "model not found",
        "not available for your account",
        "invalid configuration",
    )
    _ASK_DENY = ["Read(**)", "Write(**)", "Mcp(*:*)"]
    # Keep the Cursor child usable across shells, credential stores, proxies,
    # and enterprise CA setups without forwarding unrelated provider or cloud
    # credentials from the host process.
    _ENV_ALLOWLIST = (
        "PATH", "HOME", "USER", "LOGNAME", "SHELL",
        "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
        "SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
        "TMPDIR", "TMP", "TEMP",
        "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TERM", "NO_COLOR",
        "CURSOR_API_KEY",
        "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "all_proxy", "no_proxy",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
    )

    def __init__(self, model: str = "", cursor_path: str = "", timeout: int = 240) -> None:
        super().__init__(model=model or os.environ.get("SKILLOPT_SLEEP_CURSOR_MODEL", ""), timeout=timeout)
        self.cursor_path = resolve_cursor_path(cursor_path)

    def _command(self, workspace: str) -> List[str]:
        cmd = [
            self.cursor_path,
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--workspace",
            workspace,
            "--mode",
            "ask",
        ]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    @staticmethod
    def _terminal_result(raw: str) -> Optional[Dict[str, Any]]:
        candidates = [raw.strip()] if raw.strip() else []
        candidates.extend(line.strip() for line in raw.splitlines() if line.strip().startswith("{"))
        for candidate in reversed(candidates):
            try:
                obj = json.loads(candidate)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("type") == "result":
                return obj
        return None

    @classmethod
    def _parse_json_response(cls, raw: str) -> str:
        """Return text from the terminal successful Cursor result."""
        terminal = cls._terminal_result(raw)
        if terminal is None or terminal.get("is_error") is True:
            return ""
        result = terminal.get("result")
        if isinstance(result, str):
            return result.strip()
        return ""

    def _error(self, message: str, *, retryable: bool = False) -> CursorBackendError:
        import logging

        from skillopt_sleep.staging import redact_secrets

        self.last_call_error = str(redact_secrets(message))[:500]
        logging.getLogger("skillopt_sleep").warning("Cursor Agent call failed: %s", self.last_call_error)
        return CursorBackendError(self.last_call_error, retryable=retryable)

    @staticmethod
    def _isolated_environment(runtime_dir: str) -> Dict[str, str]:
        config_dir = os.path.join(runtime_dir, "config")
        data_dir = os.path.join(runtime_dir, "data")
        os.makedirs(config_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(config_dir, "cli-config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": 1,
                    "editor": {"vimMode": False},
                    "permissions": {
                        "allow": [],
                        "deny": CursorCliBackend._ASK_DENY,
                    },
                    "approvalMode": "allowlist",
                    "sandbox": {
                        "mode": "disabled",
                        "networkAccess": "user_config_only",
                        "networkAllowlist": [],
                    },
                    "network": {"useHttp1ForAgent": False},
                    "hasChangedDefaultModel": False,
                    "attribution": {
                        "attributeCommitsToAgent": False,
                        "attributePRsToAgent": False,
                    },
                },
                f,
                indent=2,
            )
        env = {
            key: os.environ[key]
            for key in CursorCliBackend._ENV_ALLOWLIST
            if key in os.environ
        }
        env["CURSOR_CONFIG_DIR"] = config_dir
        env["CURSOR_DATA_DIR"] = data_dir
        return env

    def _invoke_once(self, prompt: str, workspace: str) -> str:
        import shutil

        from skillopt_sleep.harvest_cursor import CURSOR_REPLAY_SENTINEL

        self.last_call_error = ""
        replay_prompt = CURSOR_REPLAY_SENTINEL + "\n\n" + prompt
        runtime_dir = ""
        try:
            runtime_dir = tempfile.mkdtemp(prefix="skillopt_sleep_cursor_runtime_")
            proc = subprocess.run(
                self._command(workspace),
                capture_output=True,
                creationflags=_NO_WINDOW,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                cwd=workspace,
                input=replay_prompt,
                env=self._isolated_environment(runtime_dir),
            )
        except subprocess.TimeoutExpired:
            raise self._error(
                f"Cursor Agent timed out after {self.timeout}s",
                retryable=True,
            )
        except Exception as exc:
            raise self._error(f"Cursor Agent spawn failed: {exc}")
        finally:
            if runtime_dir:
                shutil.rmtree(runtime_dir, ignore_errors=True)

        if proc.returncode != 0:
            raise self._error(
                f"Cursor Agent exited {proc.returncode}: {(proc.stderr or '')[:500]}"
            )
        terminal = self._terminal_result(proc.stdout or "")
        if terminal is not None and terminal.get("is_error") is True:
            detail = terminal.get("result") or terminal.get("error") or proc.stderr or ""
            raise self._error(f"Cursor Agent returned an error result: {str(detail)[:300]}")
        output = self._parse_json_response(proc.stdout or "")
        if not output:
            detail = (proc.stderr or "").strip()
            if any(marker in detail.casefold() for marker in self._AUTH_ERROR_MARKERS):
                raise self._error(
                    "Cursor Agent authentication failed"
                    + (f": {detail[:300]}" if detail else "")
                )
            if any(marker in detail.casefold() for marker in self._CONFIG_ERROR_MARKERS):
                raise self._error(
                    "Cursor Agent configuration failed"
                    + (f": {detail[:300]}" if detail else "")
                )
            raise self._error(
                "Cursor Agent returned no usable JSON response"
                + (f": {detail[:300]}" if detail else ""),
                retryable=True,
            )
        self.last_call_error = ""
        return output

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        del max_tokens
        workspace = tempfile.mkdtemp(prefix="skillopt_sleep_cursor_")
        try:
            for attempt in range(2):
                try:
                    return self._invoke_once(prompt, workspace)
                except CursorBackendError as exc:
                    if not exc.retryable or attempt == 1:
                        raise
            raise AssertionError("unreachable")
        finally:
            try:
                import shutil

                shutil.rmtree(workspace, ignore_errors=True)
            except Exception:
                pass

    def attempt_with_tools(
        self,
        task: TaskRecord,
        skill: str,
        memory: str,
        tools: List[str],
        sample_id: int = 0,
    ) -> Tuple[str, List[str]]:
        del task, skill, memory, tools, sample_id
        raise self._error(
            "Cursor tool-aware replay is temporarily disabled pending live "
            "Cursor permission-boundary validation"
        )


class DualBackend(Backend):
    """Route operations to two backends, à la SkillOpt's target vs optimizer.

      * attempt  -> TARGET backend (the model the skill is deployed on)
      * reflect  -> OPTIMIZER backend (the stronger/cheaper model writing edits)
      * judge    -> OPTIMIZER backend (graded by the optimizer when no local rule)

    This lets you optimize a skill with one model and run tasks on another, and
    is the basis of the sleep-scenario transfer experiment (optimize cheap,
    deploy expensive — or vice-versa).
    """

    name = "dual"

    def __init__(self, target: Backend, optimizer: Backend) -> None:
        self.target = target
        self.optimizer = optimizer
        self.name = f"target={target.name}/optimizer={optimizer.name}"
        # NOTE: `_target_tokens_before` (snapshotted in attempt/attempt_with_tools
        # below) is a SHARED instance attribute, not thread-local, and only the
        # cumulative-only fallback in token_delta() reads it.
        #
        # Concurrency contract (replay_batch()'s docstring has the full table):
        # * a target with token_delta() -> token_delta() returns that target's
        #   thread-local, call-local delta, so one DualBackend is safe to share
        #   across parallel replay workers;
        # * a target with only tokens_used() -> token_delta() falls back to the
        #   shared snapshot above, which races when workers overlap. Give each
        #   worker its own DualBackend, or keep SKILLOPT_SLEEP_WORKERS=1.
        # The cumulative-only fallback is supported sequentially. Do not read the
        # sequential compatibility tests as a thread-safety guarantee for it.

    def attempt(self, task, skill, memory, sample_id: int = 0):
        # Snapshot the target total before the attempt so token_delta() can report
        # a before/after diff when the target lacks the per-call delta method.
        self._target_tokens_before = self.target.tokens_used()
        return self.target.attempt(task, skill, memory, sample_id=sample_id)

    def attempt_with_tools(self, task, skill, memory, tools, sample_id: int = 0):
        self._target_tokens_before = self.target.tokens_used()
        return call_attempt_with_tools(
            self.target, task, skill, memory, tools, sample_id=sample_id
        )

    def judge(self, task, response):
        # local rule/exact judging needs no model; delegate to target which
        # already short-circuits those. For rubric judging use the optimizer.
        if task.reference_kind in {"rule", "exact"}:
            return self.target.judge(task, response)
        return self.optimizer.judge(task, response)

    def reflect(self, failures, successes, skill, memory, **kw):
        return self.optimizer.reflect(failures, successes, skill, memory, **kw)

    def _call(self, prompt, *, max_tokens=1024):
        # used by the LLM miner; prefer the optimizer (the "thinking" model)
        return self.optimizer._call(prompt, max_tokens=max_tokens)  # type: ignore[attr-defined]

    def tokens_used(self):
        return self.target.tokens_used() + self.optimizer.tokens_used()

    def token_delta(self) -> int:
        # Call-local cost for a replay attempt: replay_one() drives
        # attempt/attempt_with_tools -> the TARGET backend, so the per-attempt
        # delta is the target's. The optimizer only appears in replay via
        # judge() on the rare model-judge fallback (rule/exact/answer tasks are
        # scored locally, 0 tokens); that cost is still counted in the aggregate
        # tokens_used() (target + optimizer), so the total is not undercounted.
        delta_fn = getattr(self.target, "token_delta", None)
        if delta_fn is not None:
            return delta_fn()
        # Compatibility: a target that only implements the older tokens_used()
        # contract has no per-call delta. Report its same-thread before/after
        # difference (snapshotted in attempt/attempt_with_tools) so the per-attempt
        # cost is not silently replaced by a text-length estimate. The snapshot is
        # shared instance state, so this branch is sequential-only - see __init__.
        return max(0, self.target.tokens_used() - getattr(self, "_target_tokens_before", 0))


# ── Azure OpenAI backend (gpt-5.x via managed identity) ───────────────────────

# Endpoint -> deployments, from the intern's avail_api.md. The backend picks the
# first endpoint that hosts the requested deployment.
_AZURE_ENDPOINTS = {
    "https://oaidr9.openai.azure.com/": {"gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "o3"},
    "https://t2vgoaigpt4o6.openai.azure.com/": {"gpt-5.5", "gpt-4o-mini", "o3", "o4-mini"},
    "https://oaidr21.openai.azure.com/": {"gpt-5.5", "o3", "o4-mini"},
    "https://searchagent5.cognitiveservices.azure.com/": {"gpt-5.4-mini", "gpt-4o-mini"},
    "https://t2vgoaigpt4o.openai.azure.com/": {"gpt-5.4", "gpt-5.4-nano", "gpt-5.2", "gpt-5.1", "o3", "o4-mini"},
}
_AZURE_MI_CLIENT_ID = "8cafa2b1-a2a7-4ad9-814a-ffe4aed7e800"


class AzureOpenAIBackend(CliBackend):
    """Drives Azure OpenAI gpt-5.x deployments via managed identity, or any
    OpenAI-compatible chat-completions server via explicit compat auth.

    Mirrors the intern's blog_1 setup (avail_api.md): managed-identity auth, the
    same endpoints/deployments. Reuses CliBackend's attempt/judge/reflect prompts
    and JSON parsing; only _call() differs. openai + azure-identity are lazy
    imported so the mock/CLI paths stay dependency-free.

    OpenAI-compatible mode (opt-in, matching skillopt.model.azure_openai):
      * AZURE_OPENAI_AUTH_MODE=openai_compatible selects a plain ``openai.OpenAI``
        client with AZURE_OPENAI_API_KEY against AZURE_OPENAI_ENDPOINT.
      * SKILLOPT_SLEEP_COMPAT_MAX_TOKENS (int, default 8192) caps completion
        length via the standard ``max_tokens`` parameter in compat mode.
      * SKILLOPT_SLEEP_CHAT_EXTRA_BODY (JSON object) is passed as ``extra_body``
        for provider-specific request fields (e.g. DeepSeek's
        ``{"thinking": {"type": "enabled"}}``). Nothing provider-specific is
        inferred from model names.
    """

    name = "azure"

    _COMPAT_MODES = {"openai_compatible", "compat", "openai"}
    # Hosts the managed-identity (AAD bearer token) path may talk to. A custom
    # endpoint outside these domains must use explicit compat auth — we never
    # send Azure credentials to an arbitrary host.
    _AZURE_HOST_SUFFIXES = (".openai.azure.com", ".cognitiveservices.azure.com")

    def __init__(self, deployment: str = "", endpoint: str = "", timeout: int = 180,
                 api_version: str = "2024-12-01-preview") -> None:
        super().__init__(model=deployment or "gpt-5.5", timeout=timeout)
        self.deployment = deployment or "gpt-5.5"
        # Endpoint resolution order: explicit arg > AZURE_OPENAI_ENDPOINT env >
        # the built-in Azure endpoint table. Honoring the env var lets callers
        # point this backend at any OpenAI-compatible server (DeepSeek, a local
        # vLLM, etc.) without editing the hardcoded _AZURE_ENDPOINTS map.
        self.endpoint = (
            endpoint
            or os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
            or self._endpoint_for(self.deployment)
        )
        self.api_version = api_version
        self.name = f"azure:{self.deployment}"
        self._client = None
        # Opt-in request knobs (read once; see class docstring).
        self.compat_max_tokens = self._read_compat_max_tokens()
        self.chat_extra_body = self._read_chat_extra_body()

    @staticmethod
    def _endpoint_for(deployment: str) -> str:
        for ep, deps in _AZURE_ENDPOINTS.items():
            if deployment in deps:
                return ep
        return "https://oaidr9.openai.azure.com/"

    @classmethod
    def _compat_mode(cls) -> bool:
        return os.environ.get("AZURE_OPENAI_AUTH_MODE", "").strip().lower() in cls._COMPAT_MODES

    @staticmethod
    def _read_compat_max_tokens() -> int:
        raw = os.environ.get("SKILLOPT_SLEEP_COMPAT_MAX_TOKENS", "").strip()
        try:
            val = int(raw) if raw else 8192
            return val if val > 0 else 8192
        except ValueError:
            import logging
            logging.getLogger("skillopt_sleep").warning(
                "ignoring non-integer SKILLOPT_SLEEP_COMPAT_MAX_TOKENS=%r", raw)
            return 8192

    @staticmethod
    def _read_chat_extra_body() -> Optional[Dict[str, Any]]:
        raw = os.environ.get("SKILLOPT_SLEEP_CHAT_EXTRA_BODY", "").strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and parsed:
            return parsed
        import logging
        logging.getLogger("skillopt_sleep").warning(
            "ignoring SKILLOPT_SLEEP_CHAT_EXTRA_BODY: not a non-empty JSON object: %r",
            raw[:100])
        return None

    @staticmethod
    def _usage_tokens(usage, *, input_field: str, output_field: str) -> Optional[int]:
        """Provider-reported token total, or ``None`` when usage is unavailable.

        "The provider told us nothing" and "the provider told us zero" are
        different facts and must not collapse into the same 0. A usage object
        that carries no token counts (``usage=None``, as some SDK responses
        leave it, or a stub whose fields are all None) yields ``None`` so the
        caller keeps the ``len//4`` estimate; a usage object that reports ``0``
        is authoritative and is charged as exactly zero.
        """
        if usage is None:
            return None
        raw_in = getattr(usage, input_field, None)
        raw_out = getattr(usage, output_field, None)
        if raw_in is None and raw_out is None:
            return None

        def _as_int(value) -> int:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0
            return int(value)

        return _as_int(raw_in) + _as_int(raw_out)

    def _is_azure_host(self) -> bool:
        from urllib.parse import urlparse
        parsed = urlparse(self.endpoint)
        host = (parsed.hostname or "").lower()
        return (
            parsed.scheme.lower() == "https"
            and host.endswith(self._AZURE_HOST_SUFFIXES)
        )

    def _get_client(self):
        if self._client is None:
            # AZURE_OPENAI_AUTH_MODE=openai_compatible (matching the sibling
            # skillopt.model.azure_openai module) selects a plain OpenAI client
            # against a raw base_url. This is what makes any OpenAI-compatible
            # endpoint work: the AzureOpenAI client would otherwise rewrite the
            # URL with Azure-only query params (?api-version=...) and deployment
            # path segments, which non-Azure servers reject with a 404.
            if self._compat_mode():
                from openai import OpenAI
                self._client = OpenAI(
                    base_url=self.endpoint.rstrip("/"),
                    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
                    max_retries=4,
                )
            else:
                # Security guard: the managed-identity path attaches an Azure AD
                # bearer token to every request. Refuse to do that for a custom
                # non-Azure endpoint — leaking a live AAD token to an arbitrary
                # host must be impossible by (mis)configuration.
                if not self._is_azure_host():
                    raise ValueError(
                        "azure_openai backend: refusing to send Azure managed-identity "
                        f"credentials to non-Azure endpoint {self.endpoint!r}. For "
                        "OpenAI-compatible servers set AZURE_OPENAI_AUTH_MODE="
                        "openai_compatible and AZURE_OPENAI_API_KEY."
                    )
                from azure.identity import ManagedIdentityCredential, get_bearer_token_provider
                from openai import AzureOpenAI
                cred = ManagedIdentityCredential(client_id=_AZURE_MI_CLIENT_ID)
                tp = get_bearer_token_provider(cred, "https://cognitiveservices.azure.com/.default")
                self._client = AzureOpenAI(
                    azure_endpoint=self.endpoint, azure_ad_token_provider=tp,
                    api_version=self.api_version, max_retries=4,
                )
        return self._client

    def _call(self, prompt: str, *, max_tokens: int = 1024, retries: int = 5) -> str:
        """Call the deployment with bounded retries.

        IMPORTANT: transient failures (429 rate-limit, timeouts, 5xx) must NOT be
        silently turned into an empty string — an empty response scores 0 and
        deflates every baseline/after measure. We retry with exponential backoff
        (mirroring the research repo's retries=5) and only return "" after the
        budget is exhausted. ``time``/``random`` are used for backoff; both are
        available here (this is library code, not a Workflow script sandbox).
        """
        import random as _r
        import time as _t

        client = self._get_client()
        last_exc = None
        n_attempts = max(1, retries)
        usage_total = 0
        usage_reported = False
        for attempt in range(n_attempts):
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.deployment,
                    "messages": [{"role": "user", "content": prompt}],
                }
                # Provider-neutral request shape: compat mode speaks the
                # standard OpenAI-compatible contract (`max_tokens`); the Azure
                # gpt-5.x deployments require `max_completion_tokens`. Any
                # provider-specific body fields are opt-in via
                # SKILLOPT_SLEEP_CHAT_EXTRA_BODY (see class docstring) — never
                # inferred from the model name.
                if self._compat_mode():
                    kwargs["max_tokens"] = self.compat_max_tokens
                else:
                    kwargs["max_completion_tokens"] = 16384
                if self._compat_mode() and self.chat_extra_body:
                    kwargs["extra_body"] = self.chat_extra_body
                resp = client.chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                reported = self._usage_tokens(
                    getattr(resp, "usage", None),
                    input_field="prompt_tokens",
                    output_field="completion_tokens",
                )
                if reported is not None:
                    usage_reported = True
                    usage_total += reported
                if text:
                    # A recovered retry must not leave a stale error behind:
                    # last_call_error always reflects the LATEST outcome.
                    self.last_call_error = ""
                    if usage_reported:
                        self._record_delta(usage_total)
                        self._thread_local.charged_in_call = True
                    else:
                        # No attempt carried provider usage: leave the marker
                        # clear so _cached_call's len//4 estimate stands in.
                        # Reporting a bare 0 here would read as a free call.
                        self._thread_local.charged_in_call = False
                    return text
                # empty but no exception: model genuinely returned nothing — one
                # quick retry can help (reasoning models occasionally yield empty)
                last_exc = "empty-response"
            except Exception as e:  # noqa: BLE001
                last_exc = e
                # Surface the error so a 0.0 night is diagnosable (e.g. a 404
                # from a mis-pointed endpoint) instead of a silent empty->0.
                self.last_call_error = str(e)[:500]
            # backoff before next try (skip after the final attempt)
            if attempt < n_attempts - 1:
                _t.sleep(min(8.0, (2 ** attempt) * 0.5) + _r.random() * 0.4)
        if last_exc == "empty-response":
            # All attempts "succeeded" HTTP-wise but carried no text — say so,
            # otherwise a run of empty completions is indistinguishable from a
            # never-called backend in diagnostics.
            self.last_call_error = (
                f"{self.deployment}: empty response on all {n_attempts} attempts"
            )
        # Finalize the accumulated provider usage on EVERY exhausted-retry exit,
        # even when the last attempt raised (the paid empty attempts still count).
        if usage_reported:
            # At least one paid attempt reported usage: charge exactly that. The
            # marker keeps _cached_call from adding its length estimate on top,
            # and a reported total of 0 stays an authoritative zero.
            self._record_delta(usage_total)
            self._thread_local.charged_in_call = True
        else:
            # No attempt reported usage: usage is UNKNOWN, not zero. Leave the
            # marker clear so _cached_call records the len//4 estimate for this
            # prompt instead of a false free call.
            self._thread_local.charged_in_call = False
        return ""


class AzureResponsesBackend(AzureOpenAIBackend):
    """gpt-5.x via the **Responses API** on the high-throughput gpt4v endpoints.

    Differs from AzureOpenAIBackend in three ways, all required by the enhanced
    experiment:
      * Auth via ``AzureCliCredential`` (the logged-in user), not Managed Identity
        — the gpt4v-scus/swc accounts grant the data role to the CLI principal.
      * Calls ``client.responses.create`` (the /responses API) instead of
        chat.completions — these deployments are Responses-only.
      * Round-robins across multiple endpoints for parallel throughput; each
        worker thread binds a client for one endpoint (picked by thread index)
        so concurrent replay spreads load across all endpoints.

    A single shared ``AzureCliCredential`` token provider is reused across all
    endpoint clients (the token is cached + auto-refreshed by the provider).
    """

    name = "azure-responses"

    # the two parallel /responses endpoints (user-provided), both hosting gpt-5.5
    _RESP_ENDPOINTS = [
        "https://gpt4v-scus.openai.azure.com/",
        "https://gpt4v-swc.openai.azure.com/",
    ]

    def __init__(self, deployment: str = "", endpoints: Optional[List[str]] = None,
                 timeout: int = 180, api_version: str = "2025-04-01-preview") -> None:
        super().__init__(deployment=deployment, endpoint=(endpoints or self._RESP_ENDPOINTS)[0],
                         timeout=timeout, api_version=api_version)
        self.endpoints = list(endpoints or self._RESP_ENDPOINTS)
        self.name = f"azure-responses:{self.deployment}"
        self._token_provider = None
        self._clients: dict = {}      # endpoint -> AzureOpenAI client
        import threading as _thr
        self._lock = _thr.Lock()
        self._rr = 0                  # round-robin counter

    def _get_provider(self):
        if self._token_provider is None:
            from azure.identity import AzureCliCredential, get_bearer_token_provider
            self._token_provider = get_bearer_token_provider(
                AzureCliCredential(), "https://cognitiveservices.azure.com/.default")
        return self._token_provider

    def _client_for(self, endpoint: str):
        cl = self._clients.get(endpoint)
        if cl is None:
            from openai import AzureOpenAI
            cl = AzureOpenAI(
                azure_endpoint=endpoint, azure_ad_token_provider=self._get_provider(),
                api_version=self.api_version, max_retries=2,
            )
            self._clients[endpoint] = cl
        return cl

    def _next_endpoint(self) -> str:
        # round-robin so concurrent calls spread across all endpoints
        with self._lock:
            ep = self.endpoints[self._rr % len(self.endpoints)]
            self._rr += 1
        return ep

    def _call(self, prompt: str, *, max_tokens: int = 1024, retries: int = 5) -> str:
        import random as _r
        import time as _t
        last = None
        base_ep = self._next_endpoint()           # this call's primary endpoint
        base_idx = self.endpoints.index(base_ep)
        usage_total = 0
        usage_reported = False
        for attempt in range(max(1, retries)):
            # on retry, fail over to the other endpoint(s)
            ep = self.endpoints[(base_idx + attempt) % len(self.endpoints)]
            try:
                client = self._client_for(ep)
                resp = client.responses.create(
                    model=self.deployment, input=prompt,
                    max_output_tokens=16384,
                )
                text = (getattr(resp, "output_text", "") or "").strip()
                reported = self._usage_tokens(
                    getattr(resp, "usage", None),
                    input_field="input_tokens",
                    output_field="output_tokens",
                )
                if reported is not None:
                    usage_reported = True
                    usage_total += reported
                if text:
                    if usage_reported:
                        self._record_delta(usage_total)
                        self._thread_local.charged_in_call = True
                    else:
                        # Provider usage unavailable for this call: keep the
                        # len//4 estimate in charge instead of a false zero.
                        self._thread_local.charged_in_call = False
                    return text
                last = "empty-response"
            except Exception as e:  # noqa: BLE001
                last = e
            if attempt < retries - 1:
                _t.sleep(min(8.0, (2 ** attempt) * 0.5) + _r.random() * 0.4)
        # Same rule as AzureOpenAIBackend: charge accumulated provider usage only
        # when at least one attempt actually reported it; unknown usage falls back
        # to _cached_call's len//4 estimate rather than reading as a free call.
        if usage_reported:
            self._record_delta(usage_total)
            self._thread_local.charged_in_call = True
        else:
            self._thread_local.charged_in_call = False
        return ""


def get_backend(
    name: str,
    *,
    model: str = "",
    claude_path: str = "claude",
    codex_path: str = "",
    pi_path: str = "",
    cursor_path: str = "",
    opencode_path: str = "",
    kimi_path: str = "",
    opencode_tool_replay: bool = False,
    azure_endpoint: str = "",
    project_dir: str = "",
) -> Backend:
    n = (name or "mock").strip().lower()
    if n in {"pi", "pi_cli", "pi_coding_agent", "pi-coding-agent"}:
        return PiCliBackend(model=model, pi_path=pi_path or "pi")
    if n in {"claude", "anthropic", "claude_cli", "claude_code"}:
        return ClaudeCliBackend(model=model, claude_path=claude_path)
    if n in {"codex", "codex_cli", "openai_codex"}:
        return CodexCliBackend(model=model, codex_path=codex_path, project_dir=project_dir)
    if n in {"azure", "azure_openai", "aoai"}:
        return AzureOpenAIBackend(deployment=model, endpoint=azure_endpoint)
    if n in {"azure-responses", "azure_responses", "aoai-responses", "responses"}:
        eps = [e.strip() for e in azure_endpoint.split(",") if e.strip()] or None
        return AzureResponsesBackend(deployment=model, endpoints=eps)
    if n in {"copilot", "github_copilot", "copilot_cli", "gh_copilot"}:
        return CopilotCliBackend(model=model)
    if n in {"cursor", "cursor_agent", "cursor_cli"}:
        return CursorCliBackend(model=model, cursor_path=cursor_path)
    if n in {"kimi", "kimicode", "kimi_code", "kimi-cli", "kimi_cli"}:
        return KimiCliBackend(model=model, kimi_path=kimi_path or "kimi")
    if n in {"opencode", "opencode_cli", "opencode-cli"}:
        return OpenCodeCliBackend(
            model=model,
            opencode_path=opencode_path,
            tool_replay=opencode_tool_replay,
        )
    if n in {"handoff", "session", "file"}:
        # Lazy import: handoff_backend imports CliBackend from this module.
        from skillopt_sleep.handoff_backend import HandoffBackend
        hdir = os.environ.get("SKILLOPT_SLEEP_HANDOFF_DIR", "") or os.path.join(
            project_dir or os.getcwd(), ".skillopt-sleep-handoff"
        )
        return HandoffBackend(model=model, handoff_dir=hdir)
    if n in {"mock", ""}:
        return MockBackend()
    raise ValueError(
        f"Unknown backend: {name!r}. Supported backends are: 'azure', 'azure-responses', "
        "'claude', 'codex', 'copilot', 'cursor', 'handoff', 'mock', 'opencode', 'pi'."
    )


def build_backend(
    *,
    backend: str = "mock",
    model: str = "",
    optimizer_backend: str = "",
    optimizer_model: str = "",
    target_backend: str = "",
    target_model: str = "",
    codex_path: str = "",
    pi_path: str = "",
    cursor_path: str = "",
    opencode_path: str = "",
    kimi_path: str = "",
    opencode_tool_replay: bool = False,
    azure_endpoint: str = "",
    preferences: str = "",
    project_dir: str = "",
) -> Backend:
    """Build a single or dual backend.

    If optimizer_* or target_* are given, returns a DualBackend routing
    attempt->target and reflect/judge->optimizer. Otherwise a single backend
    from (backend, model). ``preferences`` (free text) is attached so reflect
    uses it as a prior (set on the optimizer for dual backends).
    """
    has_split = any([optimizer_backend, optimizer_model, target_backend, target_model])
    if not has_split:
        be = get_backend(
            backend,
            model=model,
            codex_path=codex_path,
            pi_path=pi_path,
            cursor_path=cursor_path,
            opencode_path=opencode_path,
            kimi_path=kimi_path,
            opencode_tool_replay=opencode_tool_replay,
            azure_endpoint=azure_endpoint,
            project_dir=project_dir,
        )
        be.preferences = preferences
        return be
    tgt = get_backend(target_backend or backend, model=target_model or model,
                      codex_path=codex_path, pi_path=pi_path, cursor_path=cursor_path,
                      opencode_path=opencode_path, opencode_tool_replay=opencode_tool_replay,
                      azure_endpoint=azure_endpoint,
                      project_dir=project_dir)
    opt = get_backend(optimizer_backend or backend, model=optimizer_model or model,
                      codex_path=codex_path, pi_path=pi_path, cursor_path=cursor_path,
                      opencode_path=opencode_path, opencode_tool_replay=opencode_tool_replay,
                      azure_endpoint=azure_endpoint,
                      project_dir=project_dir)
    opt.preferences = preferences  # reflect runs on the optimizer
    dual = DualBackend(target=tgt, optimizer=opt)
    dual.preferences = preferences
    return dual
