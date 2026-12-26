"""SkillOpt-Sleep — Stage 1: harvest.

Read the user's local Claude Code records (read-only) and normalize them
into :class:`SessionDigest` objects.

Sources (verified schema):
  * ~/.claude/history.jsonl        — one JSON/line:
        {"display": <prompt text>, "pastedContents": {...},
         "timestamp": <epoch ms>, "project": <abs path>}
  * ~/.claude/projects/<slug>/<sessionId>.jsonl — one record/line; the
    records we care about have type "user"/"assistant" and carry:
        message{role, content}, cwd, gitBranch, timestamp, sessionId, version

This module performs NO writes and NO network calls.
"""
from __future__ import annotations

import functools
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

from skillopt_sleep import cjk
from skillopt_sleep.types import SessionDigest


# Heuristic phrases that signal the user (dis)approving of prior output.
# Built-in phrases cover English and Chinese (Traditional and Simplified).
# Users can add their own phrases via the SKILLOPT_SLEEP_NEG_FEEDBACK /
# _POS_FEEDBACK env vars (comma-separated), so the capability is extensible
# without hardcoding locales.
_NEGATIVE_FEEDBACK = (
    "still broken", "still not", "still wrong", "doesn't work", "does not work",
    "not working", "that's wrong", "thats wrong", "incorrect", "wrong",
    "no,", "nope", "fix it", "didn't", "did not", "broken", "error again",
    "still failing", "still fails", "not fixed", "revert", "undo",
)
_POSITIVE_FEEDBACK = (
    "thanks", "thank you", "perfect", "great", "works now", "fixed",
    "that works", "lgtm", "looks good", "nice", "awesome", "correct",
)

_CJK_NEGATIVE_FEEDBACK = (
    "不對", "不对", "錯了", "错了", "還是不行", "还是不行", "不行",
    "沒用", "没用", "壞了", "坏了", "不是這樣", "不是这样", "重做",
    "失敗", "失败",
)
_CJK_POSITIVE_FEEDBACK = (
    "謝謝", "谢谢", "感謝", "感谢", "很好", "完美", "可以了", "沒問題",
    "没问题", "正確", "正确", "讚", "赞", "好了",
)


def _extra_phrases(env_var: str) -> tuple:
    raw = os.environ.get(env_var, "")
    return tuple(p.strip().lower() for p in raw.split(",") if p.strip())


_NEGATIVE_FEEDBACK = (
    _NEGATIVE_FEEDBACK + _CJK_NEGATIVE_FEEDBACK
    + _extra_phrases("SKILLOPT_SLEEP_NEG_FEEDBACK")
)
_POSITIVE_FEEDBACK = (
    _POSITIVE_FEEDBACK + _CJK_POSITIVE_FEEDBACK
    + _extra_phrases("SKILLOPT_SLEEP_POS_FEEDBACK")
)


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """Yield each line that is a JSON object; skip every other line.

    Lines are decoded one at a time, so a line cut mid-character (a session
    still being written) is skipped like any other malformed line instead of
    aborting the whole harvest.
    """
    try:
        with open(path, "rb") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                if isinstance(record, dict):
                    yield record
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        return


def _safe_mtime(path: str) -> float:
    """Return a sortable mtime without failing on a concurrently removed file."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _iso_epoch(value: str) -> Optional[float]:
    """Parse an ISO-8601 timestamp to epoch seconds, or None if unparseable.

    A trailing ``Z`` is UTC. A value without an offset is read in the host
    timezone: that is how state.py stores the harvest checkpoint.
    """
    try:
        normalized = value[:-1] + "+00:00" if value[-1:] in {"Z", "z"} else value
        return datetime.fromisoformat(normalized).timestamp()
    except (OverflowError, OSError, TypeError, ValueError):
        return None


def _ended_before(ended_at: str, since_iso: str) -> bool:
    """True if a session that ended at ``ended_at`` is older than the cutoff.

    Transcripts record UTC (``...Z``) while the checkpoint is local time with
    no offset, so the two are compared as instants, not as strings. A value
    that cannot be parsed falls back to the old string comparison.
    """
    ended = _iso_epoch(ended_at)
    since = _iso_epoch(since_iso)
    if ended is not None and since is not None:
        return ended < since
    return ended_at < since_iso


def _text_from_content(content: Any) -> str:
    """Flatten a message.content (str or list of blocks) into text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text" and b.get("text"):
                    parts.append(str(b["text"]))
        return "\n".join(parts)
    return ""


def _tool_names_from_content(content: Any) -> List[str]:
    names: List[str] = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name"):
                names.append(str(b["name"]))
    return names


def _skill_names_from_content(content: Any) -> List[str]:
    """Extract skill targets from Claude ``Skill`` tool-use blocks.

    Only well-formed invocations count: the block type must be ``tool_use``,
    its name exactly ``Skill``, and ``input.skill`` a non-blank string. The
    name is returned whitespace-trimmed but otherwise verbatim; no other tool
    input and no tool output is read.
    """
    names: List[str] = []
    if not isinstance(content, list):
        return names
    for b in content:
        if not isinstance(b, dict):
            continue
        if b.get("type") != "tool_use" or b.get("name") != "Skill":
            continue
        args = b.get("input")
        if not isinstance(args, dict):
            continue
        skill = args.get("skill")
        if not isinstance(skill, str):
            continue
        skill = skill.strip()
        if skill:
            names.append(skill)
    return names


@functools.lru_cache(maxsize=None)
def _phrase_re(phrase: str) -> "re.Pattern[str]":
    """Match ``phrase`` as whole words, not as a substring of a longer word.

    Plain ``in`` matching let "correct" fire inside "incorrect", "nice" inside
    "Venice", "no," inside "piano," and "undo" inside "undoes". Lookarounds
    are used instead of ``\\b`` because some phrases end in punctuation.
    """
    normalized = cjk.normalize(phrase)
    if cjk.has_cjk(normalized):
        return re.compile(re.escape(normalized))
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")


# A positive phrase directly after one of these words is not approval
# ("not great", "no thanks", "isn't correct").
_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:not|no|never|hardly)|n't)\s+(?:\w+\s+)?$"
)


def _detect_feedback(text: str) -> List[str]:
    # Curly apostrophes (common from macOS and mobile keyboards) would
    # otherwise hide "didn't" and "doesn't work".
    if cjk.has_cjk(text):
        low = cjk.normalize(text).replace("\u2019", "'")
    else:
        low = text.lower().replace("\u2019", "'")
    sig: List[str] = []
    masked = list(low)
    for ph in _NEGATIVE_FEEDBACK:
        hits = list(_phrase_re(ph).finditer(low))
        if hits:
            sig.append("neg:" + ph)
        # Blank out each matched span so a positive phrase inside it
        # ("fixed" in "not fixed") is not counted as approval too.
        for m in hits:
            masked[m.start():m.end()] = " " * (m.end() - m.start())
    masked = "".join(masked)
    for ph in _POSITIVE_FEEDBACK:
        for m in _phrase_re(ph).finditer(masked):
            if _NEGATION_BEFORE_RE.search(low[: m.start()]):
                continue
            if (
                cjk.has_cjk(ph)
                and m.start() > 0
                and low[m.start() - 1] in "不沒没別别未"
            ):
                continue
            sig.append("pos:" + ph)
            break
    return sig


# ── Issue #318: host wrappers around user text ─────────────────────────
#
# The Claude Code desktop app delivers a pasted block as the user message,
# wrapped in ``<pasted_content id="…">…</pasted_content id="…">``. The brief
# the user pasted is typed by them and is often the whole point of the
# session, so the wrapper is unwrapped instead of dropped — but only while it
# leads the message, because the same tag pair inside a prompt the user wrote
# is their content (#321 review: four literal-example cases).
_PASTED_CONTENT_LEAD_RE = re.compile(
    r"<pasted_content\b[^>]*>(.*?)</pasted_content[^>]*>",
    re.IGNORECASE | re.DOTALL,
)

# Host-injected status notes. A message that is only a reminder is host noise,
# and a reminder *prefixed* to a real request must not ride into the mined
# intent as text the user never wrote. The match is anchored by the caller:
# only the block that leads a message is removed.
_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder\b[^>]*>.*?</system-reminder\s*>", re.IGNORECASE | re.DOTALL
)

# Tags the host injects as a whole user message: expanded slash-command
# bodies, local-command output, shell-mode input and editor selections. The
# list is closed deliberately — a wrapper this list does not know about is
# treated as user text, so such a message keeps its request instead of losing
# it. <system-reminder> is listed as well as stripped, so a variant carrying
# attributes is still recognised as host noise.
_HOST_META_TAGS = (
    "command-name", "command-message", "command-args",
    "local-command-stdout", "local-command-caveat",
    "system-reminder",
    "bash-input", "bash-stdout", "bash-stderr",
    "ide_opened_file", "ide_selection",
    # VS Code Copilot Chat brackets the machine context of every request
    # (<environment_info>…</environment_info>); harvesting it leaks local
    # environment detail and was never a user prompt.
    "environment_info",
    # Background-task completion notices arrive as user messages.
    "task-notification",
)


def _strip_host_wrappers(text: str) -> str:
    """Unwrap a host's leading pasted block and drop its own leading notes.

    Both are positioned, not textual. A ``<pasted_content>`` wrapper is
    unwrapped only while it *leads* the message, which is how the host
    prepends it — and a ``<system-reminder>`` block only while it leads as
    well. Neither rule reaches inside the text the user wrote: a request that
    names the tag pair literally (an inline-code sample, a fenced XML
    example, a fixture with attributes) keeps its tags, so the harvested
    request and the mined intent stay what they typed. Stripping every
    occurrence changed both.
    """
    if "<" not in text:
        return text
    out = text
    while True:
        stripped = out.lstrip()
        pasted = _PASTED_CONTENT_LEAD_RE.match(stripped)
        if pasted is not None:
            out = pasted.group(1) + stripped[pasted.end():]
            continue
        reminder = _SYSTEM_REMINDER_RE.match(stripped)
        if reminder is not None:
            out = stripped[reminder.end():]
            continue
        return out


def _is_meta_prompt(text: str) -> bool:
    """Skip slash-commands / system noise that aren't real user intents."""
    t = _strip_host_wrappers(text).strip()
    if not t:
        return True
    if t.startswith("/") and len(t.split()) <= 3:
        return True
    if t.startswith("[Pasted text") or t.startswith("Caveat:"):
        return True
    # After compaction the host replays a model-written summary as a user turn.
    if t.startswith("This session is being continued from a previous conversation"):
        return True
    # Expanded slash-command prompts (Claude Code injects the full command
    # body as a user message, wrapped in <command-message>/<command-name>
    # tags or rendered as "# /<name> — ..." headers). Not a user intent.
    if "<command-message>" in t[:200] or "<command-name>" in t[:200]:
        return True
    if t.startswith("# /"):
        return True
    # A message that is nothing but one host tag block (`<system-reminder>`,
    # `<local-command-stdout>`, …) carries no user intent. The tag list is
    # closed on purpose: text that merely arrives wrapped in angle brackets
    # is user content, and dropping it loses the session's real request
    # (issue #318: the desktop app delivers a pasted brief that way).
    if t.startswith("<") and t.endswith(">"):
        head = t[1:].split(">", 1)[0].split(None, 1)
        return bool(head) and head[0].lower() in _HOST_META_TAGS
    return False


# ── Issue #62: filter headless replay sessions ─────────────────────────

# Prompt markers generated by the engine's own headless `claude -p` calls
# (judge, reflect, attempt). If the sole user prompt in a single-turn
# session matches any of these, the session is engine-generated, not a
# real user task.
_REPLAY_PROMPT_MARKERS = (
    "## CURRENT SKILL",
    "## FAILED TASKS",
    "## SUCCESSFUL TASKS",
    "## OUTPUT FORMAT",
    "You are a strict grader",
    "Score the response 0.0-1.0",
    "You are SkillOpt-Sleep",
    "You are an expert success-pattern analyst",
    "You are an expert failure-pattern analyst",
    "## TASK\n",
    "## SKILL\n",
    # Engine rollouts render the skill under this heading before the task.
    "## Skill\n",
)


# Producer marker for the engine's own Claude replay sessions. The Claude
# backend writes it as the first line of every prompt it sends (attempt, judge,
# reflect, miner and tool attempts), after the prompt template is rendered, so
# it does not depend on the wording of any template, default or overridden.
# Same shape as ``harvest_codex.CODEX_REPLAY_SENTINEL``: versioned, and matched
# only at the very start of the prompt. A session is recognized by who wrote
# it, not by what its text says, so a user session that quotes an engine
# prompt (or this marker) further down is kept.
CLAUDE_REPLAY_SENTINEL = "[skillopt-sleep:claude-engine:v1]"


# Sessions written by OTHER tools' sub-agents (memory observers, critic
# sub-agents, plugin self-invocations). These are multi-turn, so the
# single-turn heuristic in _is_headless_replay never catches them. If the
# FIRST user prompt matches any marker, the whole session is
# machine-generated, not a real user task.
_AGENT_SESSION_MARKERS = (
    "You are a Claude-Mem",              # claude-mem observer agent
    "Hello memory agent",                # claude-mem observer continuation
    "You are driving **SkillOpt-Sleep**",  # this plugin's own command body
) + tuple(
    # users can add markers for their own tools' agent prompts
    p.strip()
    for p in os.environ.get("SKILLOPT_SLEEP_AGENT_MARKERS", "").split(",")
    if p.strip()
)


def _is_agent_session(digest: "SessionDigest") -> bool:
    """Detect transcripts written by other tools' sub-agents (see markers)."""
    if not digest.user_prompts:
        return False
    first = digest.user_prompts[0]
    return any(marker in first for marker in _AGENT_SESSION_MARKERS)


def _is_headless_replay(digest: "SessionDigest") -> bool:
    """Detect sessions created by the engine's own headless replay calls.

    Heuristics (conservatively applied):
    1. Session has exactly 1 user turn AND
    2. The sole prompt starts with ``CLAUDE_REPLAY_SENTINEL`` (written by the
       Claude backend), OR matches engine-generated patterns (grader/reflect)
       from releases that predate the sentinel, OR the session lasted < 3
       seconds (programmatic, not interactive).
    Multi-turn sessions are always kept (interactive by definition).
    """
    if digest.n_user_turns > 1:
        return False
    if digest.n_user_turns == 0:
        # Every user turn was filtered as host noise or engine input, so there
        # is no user intent to mine. Such a record must not be admitted: it
        # would take a slot under --max-sessions and yield no task, displacing
        # a real session (review of #318). A pasted brief is not this case —
        # it now survives the filter as a user turn.
        return True
    prompt = digest.user_prompts[0] if digest.user_prompts else ""
    # Provenance, not content: only a prompt that begins with the marker was
    # sent by the engine. Quoting the marker later in a message does not count.
    # The backend writes the marker and a blank line; a CLI on Windows may
    # record that line break as CRLF.
    if prompt.startswith(CLAUDE_REPLAY_SENTINEL) and prompt[
        len(CLAUDE_REPLAY_SENTINEL):
    ].startswith(("\n\n", "\r\n")):
        return True
    for marker in _REPLAY_PROMPT_MARKERS:
        if marker in prompt:
            return True
    # Sub-3-second single-turn sessions with short prompts are almost
    # certainly programmatic (engine grader/judge calls).  We require the
    # prompt to also be short (<200 chars) to avoid false-positives on
    # real one-shot questions that Claude happens to answer quickly.
    if digest.started_at and digest.ended_at and len(prompt) < 200:
        try:
            fmt = "%Y-%m-%dT%H:%M:%S"
            start = datetime.strptime(digest.started_at[:19], fmt)
            end = datetime.strptime(digest.ended_at[:19], fmt)
            if (end - start).total_seconds() < 3:
                return True
        except (ValueError, TypeError):
            pass
    return False


# ── Issue #319: single-turn transcripts a local hook re-runs verbatim ──

# A hook that summarises the previous session on a timer (for example every
# hour) writes one single-turn transcript per run: a machine-written prompt
# and one answer. The prompt is the hook's own template, so its leading text
# is identical in every run while the payload it embeds differs. Neither
# `_is_headless_replay` nor `_is_agent_session` matches those templates — they
# are another tool's, not the engine's or a known sub-agent's — and in the
# Claude Code desktop app the headless runs carry entrypoint
# "claude-desktop", like interactive ones, so `entrypoint` cannot separate
# them either. They arrive at a fixed cadence, so they used to fill
# `--max-sessions` (harvest walks newest first and stops at the cap) and push
# real interactive sessions out of the night entirely.
#
# The signal available to a tool that cannot know another tool's templates is
# recurrence: one prompt prefix shared by several single-turn sessions of the
# same harvest window. Real one-shot prompts repeat verbatim too, so a
# candidate must additionally be long enough that the shared prefix is
# boilerplate — a machine template carries the run's own payload past it.
#
# Recurrence alone cannot tell the two apart, though. Three people (or the same
# person three times) asking for a code review against one long shared
# checklist is structurally identical: one single-turn session each, a long
# common prefix, a different task after it. Calling those "machine-generated"
# would be a guess about who produced them, and dropping user tasks is worse
# than harvesting a hook's own summary sessions — those are noise, but a lost
# task is a lost night. So the filter is **off by default** and enabled per
# project with ``SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS``; what remains is a
# mitigation for a hook whose runs the user has recognized, not a claim the
# harvester can make on its own.
_REPEAT_PREFIX_CHARS = 120

# Sessions that must share a prompt prefix before it counts as a template.
# 0 disables the filter, and is the default (see above).
_DEFAULT_REPEAT_MIN_SESSIONS = 0


def _repeat_min_sessions() -> int:
    """How many sessions a prompt prefix must recur in (Issue #319).

    ``SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS`` overrides the default of
    ``_DEFAULT_REPEAT_MIN_SESSIONS`` (0 — off). A project that recognizes a
    hook's hourly summary template opts in by setting it to the number of runs
    that shape its window (3 by default in the documentation); ``0`` keeps the
    filter off even when an earlier shell exported a larger value. Read per
    call so a long-running process — and the tests — can change it without
    reloading the module.
    """
    raw = os.environ.get("SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS", "").strip()
    if not raw:
        return _DEFAULT_REPEAT_MIN_SESSIONS
    try:
        return max(0, int(raw))
    except ValueError:
        import logging
        logging.getLogger("skillopt_sleep").warning(
            "ignoring non-integer SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS=%r", raw
        )
        return _DEFAULT_REPEAT_MIN_SESSIONS


def _repeat_prefix(digest: "SessionDigest") -> str:
    """Normalized leading text of a single-turn session, or "" if ineligible.

    Multi-turn sessions are interactive by definition, and a prompt shorter
    than ``_REPEAT_PREFIX_CHARS`` is dropped because then the *whole* prompt
    would have to repeat — the shape of a real recurring one-liner, not of a
    template with a fresh payload appended.
    """
    if digest.n_user_turns != 1:
        return ""
    prompt = (digest.user_prompts[0] if digest.user_prompts else "").strip()
    if len(prompt) < _REPEAT_PREFIX_CHARS:
        return ""
    # Case and whitespace are uninteresting here: a template re-rendered with
    # different line wrapping is still the same template.
    return " ".join(prompt[:_REPEAT_PREFIX_CHARS].lower().split())


def _repeated_template_sessions(
    digests: List["SessionDigest"], min_sessions: int
) -> set:
    """Session ids whose prompt prefix recurs across `min_sessions` sessions.

    The name says what was measured — a repeated prompt template — because the
    producer is not something this function can know. Off unless a project opts
    in via ``SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS``.
    """
    if min_sessions <= 0:
        return set()
    groups: Dict[str, List[str]] = {}
    for d in digests:
        key = _repeat_prefix(d)
        if key:
            groups.setdefault(key, []).append(d.session_id)
    repeated: set = set()
    for ids in groups.values():
        if len(ids) >= min_sessions:
            repeated.update(ids)
    return repeated


def format_harvest_note(stats: Optional[Dict[str, int]]) -> str:
    """One-line suffix describing what ``harvest()`` filtered out (#319).

    Empty when there is nothing worth reporting, so callers can append it
    unconditionally.
    """
    if not stats:
        return ""
    parts: List[str] = []
    repeats = int(stats.get("repeated_template_sessions", 0) or 0)
    if repeats:
        parts.append(f"{repeats} repeated-template sessions")
    over_cap = int(stats.get("skipped_by_cap", 0) or 0)
    if over_cap:
        parts.append(f"{over_cap} past the session cap")
    if not parts:
        return ""
    return f" (skipped: {', '.join(parts)})"


def digest_transcript(path: str) -> Optional[SessionDigest]:
    """Build a SessionDigest from one ``<sessionId>.jsonl`` transcript."""
    session_id = os.path.splitext(os.path.basename(path))[0]
    project = ""
    git_branch = ""
    started = ""
    ended = ""
    user_prompts: List[str] = []
    assistant_finals: List[str] = []
    tools: List[str] = []
    skills: List[str] = []
    files: List[str] = []
    feedback: List[str] = []
    feedback_by_turn: List[List[str]] = []
    n_user = 0
    n_asst = 0

    for rec in _iter_jsonl(path):
        rtype = rec.get("type")
        ts = rec.get("timestamp")
        if isinstance(ts, str) and ts:
            if not started:
                started = ts
            ended = ts
        if rec.get("cwd") and not project:
            project = str(rec.get("cwd"))
        if rec.get("gitBranch") and not git_branch:
            git_branch = str(rec.get("gitBranch"))
        if rtype == "file-history-snapshot":
            snap = rec.get("snapshot") or rec.get("files") or {}
            if isinstance(snap, dict):
                files.extend([str(k) for k in list(snap.keys())[:20]])
        # Newer Claude Code versions also persist raw API payloads as
        # ``api-request-blob`` records. They carry a ``message`` with role
        # "user" but no ``isMeta`` flag, so a loaded skill's body, tool results
        # and task notifications would otherwise read as things the user typed.
        if rtype not in (None, "user", "assistant"):
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            # Claude Code marks text it injects on the user's behalf with
            # isMeta: a loaded skill's SKILL.md body, messages relayed from
            # other sessions, usage-limit notices. The user typed none of it.
            # A body that names a known agent session is still kept, so
            # _is_agent_session can drop the whole session as before.
            # Host wrappers are removed before the meta test: a pasted brief
            # (#318) is user content, and a <system-reminder> prefix must not
            # ride into the intent (see _strip_host_wrappers).
            text = _strip_host_wrappers(_text_from_content(content))
            if rec.get("isMeta") is True and not any(
                marker in text for marker in _AGENT_SESSION_MARKERS
            ):
                continue
            if text and not _is_meta_prompt(text):
                n_user += 1
                user_prompts.append(text.strip())
                turn_signals = _detect_feedback(text)
                feedback.extend(turn_signals)
                feedback_by_turn.append(turn_signals)
        elif role == "assistant":
            n_asst += 1
            tools.extend(_tool_names_from_content(content))
            skills.extend(_skill_names_from_content(content))
            text = _text_from_content(content)
            if text.strip():
                assistant_finals.append(text.strip())

    if n_user == 0 and n_asst == 0:
        return None

    # de-dup tools/files preserving order
    def _dedup(xs: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return SessionDigest(
        session_id=session_id,
        project=project,
        git_branch=git_branch,
        started_at=started,
        ended_at=ended,
        user_prompts=user_prompts,
        assistant_finals=assistant_finals[-5:],  # last few finals are the useful ones
        tools_used=_dedup(tools),
        skills_used=_dedup(skills),
        files_touched=_dedup(files),
        feedback_signals=feedback,
        feedback_by_turn=feedback_by_turn,
        n_user_turns=n_user,
        n_assistant_turns=n_asst,
        raw_path=path,
    )


def _git_root(path: str) -> str:
    """Nearest ancestor of `path` holding a .git entry, else "".

    A .git *file* (worktree/submodule) counts too, so `os.path.exists` is used
    rather than isdir.
    """
    cur = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return ""
        cur = parent


def _ancestor_in_scope(ancestor: str, invoked: str) -> bool:
    """True when a session rooted at `ancestor` may belong to `invoked`.

    A session started higher up than the invoked project is in scope only when
    it is still inside the invoked project's git root, so invoking from
    `repo/sub` keeps the sessions started at `repo`. $HOME and the filesystem
    root are never in scope: they are shared by every project, so admitting
    them is what previously pulled every $HOME-rooted session into every
    project below it. Without a git root the ancestor walk stops there.
    """
    home = os.path.expanduser("~")
    if ancestor in (os.path.abspath(home), _resolved(home), os.path.abspath(os.sep)):
        return False
    root = _git_root(invoked)
    if root:
        return ancestor == root or ancestor.startswith(root + os.sep)
    return True


def _invoked_scope_matches(a: str, b: str) -> bool:
    """`invoked` scope test for a session path `a` and invoked path `b`."""
    if a == b or a.startswith(b + os.sep):
        return True
    if not b.startswith(a + os.sep):
        return False
    return _ancestor_in_scope(a, b)


def _resolved(path: str) -> str:
    """os.path.realpath, or abspath for a path realpath rejects (e.g. a NUL)."""
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):
        return os.path.abspath(path)


def _project_matches(project: str, scope: Any, invoked: str) -> bool:
    # Paths are compared as written and with symlinks resolved: Claude Code
    # records the physical cwd, while --project keeps the path as typed, so
    # `--project "$(pwd)"` from a symlinked ~/code/app (or /tmp/x on macOS)
    # names the same directory another way. An empty recorded path is not
    # resolved: it would stand for this process's cwd.
    if scope == "all":
        return True
    if isinstance(scope, (list, tuple)):
        return any(
            os.path.abspath(project) == os.path.abspath(p)
            or (bool(project) and _resolved(project) == _resolved(p))
            for p in scope
        )
    # "invoked": match the invoked project (or a subdir of it)
    if not invoked:
        return True
    if _invoked_scope_matches(os.path.abspath(project), os.path.abspath(invoked)):
        return True
    return bool(project) and _invoked_scope_matches(_resolved(project), _resolved(invoked))


def harvest(
    transcripts_dir: str,
    *,
    scope: Any = "all",
    invoked_project: str = "",
    since_iso: Optional[str] = None,
    limit: int = 0,
    stats: Optional[Dict[str, int]] = None,
) -> List[SessionDigest]:
    """Walk ~/.claude/projects and return digests matching scope/time.

    Parameters
    ----------
    transcripts_dir : str    ~/.claude/projects
    scope : "all" | "invoked" | list[path]
    invoked_project : str    used when scope == "invoked"
    since_iso : str|None      ISO8601; only sessions ending after this are kept
    limit : int               cap number of digests (0 = no cap)
    stats : dict|None         filled in place with what was filtered out:
                              ``candidates`` (in scope and in window),
                              ``repeated_template_sessions`` (dropped as a
                              re-run template, see
                              `_repeated_template_sessions`),
                              ``skipped_by_cap`` (in scope, but past `limit`),
                              and ``sessions`` (returned). Callers use
                              `format_harvest_note` to report them.

    With the repeat filter off (the default, see `_repeat_min_sessions`) this
    is a single bounded pass: transcripts are digested newest-first and the walk
    stops at `limit`. With the filter opted into, the window is scanned in full
    before `limit` is applied, because a repeated template can only be
    recognized by comparing it with the rest of the window and it must not be
    counted against the cap it used to fill.
    """
    digests: List[SessionDigest] = []
    if not os.path.isdir(transcripts_dir):
        return digests

    paths: List[str] = []
    for root, _dirs, files in os.walk(transcripts_dir):
        # Sub-agent sidechain transcripts (<session>/subagents/agent-*.jsonl)
        # are Claude-authored prompts, not user tasks — never harvest them.
        if os.path.basename(root) == "subagents":
            continue
        for fn in files:
            if fn.endswith(".jsonl") and not fn.startswith("agent-"):
                paths.append(os.path.join(root, fn))
    # newest first by mtime
    paths.sort(key=_safe_mtime, reverse=True)

    candidates: List[SessionDigest] = []
    repeat_min = _repeat_min_sessions()

    def _eligible(d: SessionDigest) -> bool:
        if _is_headless_replay(d):
            return False  # Issue #62: skip engine's own headless replay sessions
        if _is_agent_session(d):
            return False  # skip other tools' sub-agent transcripts (claude-mem etc.)
        if not _project_matches(d.project or "", scope, invoked_project):
            return False
        if since_iso and d.ended_at and _ended_before(d.ended_at, since_iso):
            # Note: files are sorted by mtime but we compare the embedded
            # ended_at timestamp — mtime can diverge (copy/touch), so we
            # cannot break here; we must continue to check all files.
            return False
        return True

    for p in paths:
        d = digest_transcript(p)
        if d is None or not _eligible(d):
            continue
        if repeat_min <= 0:
            # The repeat filter is off (the default): keep the single bounded
            # pass older releases ran, so `limit=N` digests N transcripts
            # rather than the whole eligible window.
            digests.append(d)
            if limit and len(digests) >= limit:
                break
        else:
            candidates.append(d)

    if repeat_min <= 0:
        if stats is not None:
            stats.update(
                candidates=len(digests),
                repeated_template_sessions=0,
                skipped_by_cap=0,
                sessions=len(digests),
            )
        return digests

    # Issue #319 (opt-in): a local hook's single-turn summary sessions arrive
    # hourly. They are transcript noise, not the user's tasks, so drop them
    # before the cap rather than letting them consume it.
    repeated = _repeated_template_sessions(candidates, repeat_min)
    kept = [d for d in candidates if d.session_id not in repeated]
    digests = kept[:limit] if limit else kept

    if stats is not None:
        stats.update(
            candidates=len(candidates),
            repeated_template_sessions=len(repeated),
            skipped_by_cap=len(kept) - len(digests),
            sessions=len(digests),
        )
    return digests
