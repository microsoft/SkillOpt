"""SkillOpt-Sleep — rule-based judges (gbrain-evals compatible).

Implements the programmatic check operators used by gbrain-evals'
skillopt-v1 benchmark so we can score skill outputs locally, with NO judge
API call:

  * section_present <name>   — legacy strict heading/bold/label check
  * section_contains <name>  — an ATX markdown heading contains literal <name>
  * regex <pattern>          — the pattern matches the response
  * max_chars <n>            — response length <= n
  * min_chars <n>            — response length >= n
  * contains <text>          — substring present (case-insensitive)
  * not_contains <text>      — substring absent (case-insensitive)
  * no_refusal               — the response is not a bare refusal/abstention
  * tool_called <name>       — a tool with <name> was invoked (needs a tool loop;
                               in single-shot replay we approximate via an
                               explicit "TOOL_CALL: <name>" marker the agent emits;
                               once tool calls were measured, only the measured
                               calls count -- see ``verified_tools``)

Ops divide into two families, and the distinction is load-bearing:

  * *shape* ops (section_present, section_contains, max_chars, min_chars)
    constrain how an answer is formatted. They are trivially satisfiable by an
    optimizer — adding a heading scores 1.0 without the answer improving at all.
  * *outcome* ops (contains, not_contains, no_refusal, regex, tool_called)
    constrain what the answer actually does.

A judge built only from shape ops is a formatting checker, not a grader; see
:func:`is_shape_only`. Callers should prefer an outcome-based judge (rubric or
outcome ops) so the gate cannot be won by reformatting.

A task whose judge is {"kind": "rule", "checks": [...]} passes (hard=1.0) iff
ALL checks pass; soft = fraction of checks passed. This mirrors gbrain's
all-checks-must-pass rule scoring and gives the gate a smooth signal.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from markdown_it import MarkdownIt

_MARKDOWN_BLOCKS = MarkdownIt("commonmark").disable("inline")


def _section_present(response: str, name: str) -> bool:
    # a markdown heading line (#, ##, ...) or bold line that contains `name`
    pat = re.compile(
        r"(?im)^\s{0,3}(#{1,6}\s*.*%s|\*\*.*%s.*\*\*\s*:?)\s*$" % (re.escape(name), re.escape(name))
    )
    if pat.search(response or ""):
        return True
    # also accept "Name:" style label at line start
    label = re.compile(r"(?im)^\s*%s\s*:" % re.escape(name))
    return bool(label.search(response or ""))


def _section_contains(response: str, name: str) -> bool:
    """Whether an ATX Markdown heading contains ``name`` literally.

    Unlike the legacy ``section_present`` check, this opt-in operator permits
    text before and after the requested name, such as numbering, translations,
    or subtitles. Only ATX heading lines with one to six markers and up to three
    leading spaces outside fenced code blocks are inspected. ``casefold`` gives
    literal, Unicode-aware, case-insensitive matching without interpreting
    regex metacharacters.
    """
    needle = name.casefold()
    heading = re.compile(r"(?m)^ {0,3}#{1,6}(?:[ \t]+|$)([^\n]*)$")
    text = response or ""
    if "```" in text or "~~~" in text:
        lines_and_endings = re.split(r"(\r\n?|\n)", text)
        for token in _MARKDOWN_BLOCKS.parse(text):
            if token.type == "fence" and token.map:
                start, end = token.map
                for line in range(start, end):
                    lines_and_endings[2 * line] = ""
        text = "".join(lines_and_endings)
    return any(needle in match.group(1).casefold() for match in heading.finditer(text))


_REFUSAL_PREFIXES = (
    "cannot complete",
    "i cannot",
    "i can't",
    "i'm unable",
    "i am unable",
    "unable to complete",
    "sorry, i can't",
    "sorry, i cannot",
    "no can do",
)


def _is_refusal(response: str) -> bool:
    """Detect a bare refusal: an abstention with no substantive work reported.

    A refusal that still explains what was searched and what is missing is a
    useful answer, so only short responses whose opening is an abstention count.
    """
    text = (response or "").strip()
    if not text:
        return True
    # Strip leading markdown markers -- blockquote (>), list bullets (-, *),
    # numbered items (1. / 1)), emphasis and headings -- BEFORE bounding the
    # head, so a refusal cannot hide behind >160 marker characters.
    content = re.sub(r"^(?:[>\-*_#\s]|\d+[.)])+", "", text)
    # Fold typographic apostrophes (U+2018/U+2019) to "'" so "I can’t" matches
    # the "i can't" prefix; models often emit the curly form.
    head = content[:160].lower().replace("\u2019", "'").replace("\u2018", "'")
    if not any(head.startswith(p) for p in _REFUSAL_PREFIXES):
        return False
    # A long response that opens with an abstention still did the work of
    # explaining why; only terse dead-ends are refusals.
    return len(content) < 600


def _check(op: str, arg: Any, response: str,
           tools_called: List[str], verified_tools: bool = False) -> Tuple[bool, str]:
    """Evaluate one check.

    Returns ``(passed, problem)``. ``problem`` is non-empty only when the check
    itself is malformed (e.g. an unparseable regex) rather than simply unmet —
    the two need opposite fixes, so they must not look alike in the rationale.

    ``verified_tools`` means ``tools_called`` was measured by a tool route, so
    a ``TOOL_CALL:`` marker in the response text is a self-report, not
    evidence, and must not satisfy ``tool_called``.
    """
    r = response or ""
    if op == "section_present":
        return _section_present(r, str(arg)), ""
    if op == "section_contains":
        return _section_contains(r, str(arg)), ""
    if op == "regex":
        try:
            return bool(re.search(str(arg), r)), ""
        except re.error as exc:
            # A malformed pattern can never match, so it would fail every
            # rollout forever and read exactly like a model that never
            # complies. Surface it instead of hiding it behind a False.
            return False, f"invalid regex ({exc})"
    if op in ("max_chars", "min_chars"):
        # Same parser and limits as validate_checks(): a bound it rejects can
        # reach scoring from an unvalidated import, and int() would raise on
        # it or silently truncate it. Fail closed and say so, as for a regex.
        try:
            bound = char_bound(arg)
        except (OverflowError, TypeError, ValueError):
            bound = -1
        if bound < 0:
            return False, f"invalid char bound ({arg!r})"
        return (len(r) <= bound if op == "max_chars" else len(r) >= bound), ""
    if op == "contains":
        return str(arg).lower() in r.lower(), ""
    if op == "not_contains":
        return str(arg).lower() not in r.lower(), ""
    if op == "no_refusal":
        return not _is_refusal(r), ""
    if op == "tool_called":
        name = str(arg).lower()
        if any(name == t.lower() for t in tools_called):
            return True, ""
        if verified_tools:
            return False, ""
        # single-shot approximation: the agent emits an explicit marker
        return bool(re.search(r"(?i)\btool_call\s*:\s*%s\b" % re.escape(name), r)), ""
    # unknown op: do not block
    return True, ""


KNOWN_OPS = frozenset({
    "section_present", "section_contains", "regex", "max_chars", "min_chars",
    "contains", "not_contains", "no_refusal", "tool_called",
})

# Ops that only constrain formatting. An optimizer satisfies these by editing
# the output template, which is why a judge made solely of them is gameable.
SHAPE_OPS = frozenset({
    "section_present", "section_contains", "max_chars", "min_chars",
})


def is_shape_only(judge: Any) -> bool:
    """True when every check in ``judge`` merely constrains formatting.

    Such a judge cannot distinguish a better answer from a reformatted one, so
    callers should prefer outcome grading (a rubric) instead of trusting it.
    """
    if not isinstance(judge, dict):
        return False
    checks = judge.get("checks", []) or []
    if not isinstance(checks, list) or not checks:
        return False
    ops = [c.get("op") for c in checks if isinstance(c, dict)]
    if not ops or len(ops) != len(checks):
        return False
    return all(op in SHAPE_OPS for op in ops)


def char_bound(arg: Any) -> int:
    """Parse a ``max_chars``/``min_chars`` argument, or raise ``ValueError``.

    Shared by :func:`validate_checks` and the LLM miner so the accepted shapes
    cannot drift apart: a miner that emits a bound the validator later rejects
    produces a tasks file that fails its own validation. ``bool`` is refused
    (it is an ``int`` subclass, so ``int(True)`` would silently become 1) and a
    non-integral float is refused rather than truncated.
    """
    if isinstance(arg, bool):
        raise ValueError("bool is not a char bound")
    if isinstance(arg, int):
        return arg
    if isinstance(arg, float):
        if not arg.is_integer():
            raise ValueError("non-integral float is not a char bound")
        return int(arg)  # may raise OverflowError for inf/nan
    if isinstance(arg, str) and re.fullmatch(r"[+-]?\d+", arg.strip()):
        return int(arg.strip())
    raise ValueError("not a char bound")


def validate_checks(judge: Any) -> Tuple[List[str], List[str]]:
    """Return ``(errors, warnings)`` for a rule judge's checks.

    An *error* means the check can never behave as written — a regex that does
    not compile always scores 0.0, which is indistinguishable from a model that
    never complies. A *warning* means the check is accepted but toothless, e.g.
    an unknown op, which :func:`_check` deliberately lets pass.
    """
    errors: List[str] = []
    warnings: List[str] = []
    if judge is not None and not isinstance(judge, dict):
        return [f"judge must be an object, got {type(judge).__name__}"], warnings
    checks = (judge or {}).get("checks", []) or []
    if not isinstance(checks, list):
        return [f"judge 'checks' must be an array, got {type(checks).__name__}"], warnings
    for i, c in enumerate(checks):
        if not isinstance(c, dict):
            errors.append(f"check #{i} is not an object")
            continue
        op = c.get("op", "")
        arg = c.get("arg")
        if not isinstance(op, str):
            errors.append(
                f"check #{i} op must be a string, got {type(op).__name__}"
            )
            continue
        if op in {
            "regex", "section_present", "section_contains", "contains",
            "tool_called", "not_contains",
        } and (
            arg is None or not str(arg).strip()
        ):
            errors.append(f"check #{i} {op} needs a non-empty arg")
            continue
        if op == "regex":
            try:
                re.compile(str(arg))
            except re.error as exc:
                errors.append(f"check #{i} regex does not compile ({exc}): {arg!r}")
        elif op in {"max_chars", "min_chars"}:
            try:
                bound = char_bound(arg)
            except (OverflowError, TypeError, ValueError):
                errors.append(f"check #{i} {op} needs an integer arg, got {arg!r}")
            else:
                if bound < 0:
                    errors.append(f"check #{i} {op} cannot be negative, got {bound}")
                elif op == "min_chars" and bound == 0:
                    warnings.append(f"check #{i} min_chars=0 always passes")
        elif op not in KNOWN_OPS:
            warnings.append(f"check #{i} has unknown op {op!r} — it always passes")
    if not errors and is_shape_only(judge):
        warnings.append(
            "judge is shape-only (formatting checks); it can be satisfied by "
            "reformatting rather than by a better answer"
        )
    return errors, warnings


def _semantic_failure(check: Dict[str, Any], problem: str = "") -> str:
    """Describe an unmet check without exposing its implementation syntax.

    Rule-judge details are evidence, not instructions for the optimizer. In
    particular, copying a regex into reflection lets an evolving skill learn
    the verifier rather than the intended behavior. An operator-supplied
    plain-language description is the strongest signal; conservative built-in
    descriptions are used for legacy checks that do not carry one.
    """
    if problem:
        return (
            "The evaluator configuration is invalid; do not change the skill "
            "based on this result."
        )

    op = str(check.get("op", ""))
    arg = check.get("arg")
    description = check.get("description")
    if isinstance(description, str) and description.strip():
        cleaned = description.strip()
        # A generated or hand-authored description may accidentally copy the
        # regex it is meant to explain. Fail closed instead of laundering the
        # verifier implementation into the optimizer channel.
        if op != "regex" or not isinstance(arg, str) or arg not in cleaned:
            return cleaned

    if op == "max_chars":
        return f"Keep the entire response at or below {arg} characters."
    if op == "min_chars":
        return f"Provide at least {arg} characters of substantive response."
    if op == "section_present":
        return f"Include a section or heading titled {arg!r}."
    if op == "section_contains":
        return f"Include {arg!r} in an ATX markdown heading."
    if op == "contains":
        return f"The response must include the required concept or phrase {arg!r}."
    if op == "not_contains":
        return f"The response included prohibited content related to {arg!r}."
    if op == "no_refusal":
        return "Complete the task instead of refusing it."
    if op == "tool_called":
        return f"Actually call the {arg!r} tool while completing the task."
    if op == "regex":
        return "The response did not satisfy a private content or format requirement."
    return "The response did not satisfy one of the task requirements."


def score_rule_judge_with_feedback(
    judge: Dict[str, Any],
    response: str,
    tools_called: List[str] | None = None,
    *,
    verified_tools: bool = False,
) -> Tuple[float, float, str, str]:
    """Return scores, audit rationale, and optimizer-safe feedback.

    Pass ``verified_tools=True`` when ``tools_called`` came from a tool route
    (``attempt_with_tools``); the response's own ``TOOL_CALL:`` markers are
    then ignored for ``tool_called`` checks.
    """
    checks = (judge or {}).get("checks", []) or []
    if not checks:
        return (
            0.0,
            0.0,
            "no checks",
            "The evaluator has no checks; do not change the skill based on this result.",
        )
    tools_called = tools_called or []
    passed = 0
    failed_desc: List[str] = []
    semantic_failures: List[str] = []
    for c in checks:
        ok, problem = _check(
            c.get("op", ""), c.get("arg"), response, tools_called, verified_tools
        )
        if ok:
            passed += 1
        else:
            desc = f"{c.get('op')}={c.get('arg')}"
            if problem:
                desc += f" [{problem}]"
            failed_desc.append(desc)
            semantic_failures.append(_semantic_failure(c, problem))
    soft = passed / len(checks)
    hard = 1.0 if passed == len(checks) else 0.0
    rationale = "all checks passed" if hard else "failed: " + ", ".join(failed_desc)
    feedback = " ".join(dict.fromkeys(semantic_failures))
    return hard, soft, rationale, feedback


def score_rule_judge(
    judge: Dict[str, Any],
    response: str,
    tools_called: List[str] | None = None,
    *,
    verified_tools: bool = False,
) -> Tuple[float, float, str]:
    """Return the backward-compatible (hard, soft, rationale) tuple."""
    hard, soft, rationale, _feedback = score_rule_judge_with_feedback(
        judge, response, tools_called, verified_tools=verified_tools
    )
    return hard, soft, rationale
