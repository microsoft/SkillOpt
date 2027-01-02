"""Tests for the SkillOpt-Sleep engine.

Pure-stdlib (unittest), deterministic, no API key, no third-party deps.
Run:  python3.12 -m pytest tests/test_sleep_engine.py
  or: python3.12 -m unittest skillopt_sleep ... (see bottom)
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from skillopt_sleep.backend import MockBackend, exact_score, keyword_soft_score
from skillopt_sleep.config import load_config
from skillopt_sleep.consolidate import consolidate
from skillopt_sleep.cycle import _render_report_md, run_sleep_cycle
from skillopt_sleep.experiments.personas import programmer_persona, researcher_persona
from skillopt_sleep.harvest import _detect_feedback, _is_meta_prompt, digest_transcript
from skillopt_sleep.memory import apply_edits, current_learned_lines, extract_learned, set_learned
from skillopt_sleep.mine import (
    assign_splits,
    filter_tasks_for_target,
    group_tasks_by_skill_hint,
    heuristic_mine,
    mine,
)
from skillopt_sleep.staging import adopt
from skillopt_sleep.types import (
    EditRecord,
    SessionDigest,
    SkillGroupReport,
    SleepReport,
    TaskRecord,
)


class TestScoring(unittest.TestCase):
    def test_exact_score(self):
        self.assertEqual(exact_score("arXiv:1706.03762", "the id is arXiv:1706.03762 ok"), 1.0)
        self.assertEqual(exact_score("arXiv:1706.03762", "approximately arXiv:1706.037"), 0.0)

    def test_keyword_soft(self):
        self.assertGreater(keyword_soft_score("add login form", "please add the login form"), 0.5)


class TestMemoryEdits(unittest.TestCase):
    def test_add_and_dedup(self):
        doc = set_learned("# skill\n", [])
        doc2, applied = apply_edits(doc, [EditRecord("skill", "add", "Rule A"),
                                          EditRecord("skill", "add", "Rule A")])
        self.assertEqual(len(applied), 1)
        self.assertIn("Rule A", extract_learned(doc2))

    def test_protected_region_roundtrip(self):
        base = "# My hand-written skill\nkeep me\n"
        doc = set_learned(base, ["Rule X"])
        self.assertIn("keep me", doc)
        self.assertEqual(current_learned_lines(doc), ["Rule X"])
        # replacing learned region must preserve hand-written content
        doc2 = set_learned(doc, ["Rule Y"])
        self.assertIn("keep me", doc2)
        self.assertEqual(current_learned_lines(doc2), ["Rule Y"])

    def test_replace_and_delete(self):
        doc = set_learned("", ["old rule about commits"])
        doc, _ = apply_edits(doc, [EditRecord("skill", "replace", "new rule", anchor="old rule")])
        self.assertIn("new rule", extract_learned(doc))
        doc, _ = apply_edits(doc, [EditRecord("skill", "delete", "", anchor="new rule")])
        self.assertEqual(current_learned_lines(doc), [])


class TestHarvest(unittest.TestCase):
    def test_feedback_detection(self):
        self.assertTrue(any(s.startswith("neg:") for s in _detect_feedback("this is still broken")))
        self.assertTrue(any(s.startswith("pos:") for s in _detect_feedback("perfect, thanks")))

    def test_meta_prompt_filter(self):
        self.assertTrue(_is_meta_prompt("/clear"))
        self.assertTrue(_is_meta_prompt("<system-reminder>x</system-reminder>"))
        self.assertFalse(_is_meta_prompt("please refactor the auth module"))

    def test_headless_replay_duration_compares_instants_with_offsets_and_subseconds(self):
        from skillopt_sleep.harvest import SessionDigest, _is_headless_replay

        # 10-second real session expressed across different UTC offsets:
        # 10:00:00+02:00 == 08:00:00Z, ended 10s later at 08:00:10Z.
        cross_tz_real = SessionDigest(
            session_id="s-cross-tz",
            project="/repo/example",
            started_at="2026-08-01T10:00:00+02:00",
            ended_at="2026-08-01T08:00:10Z",
            user_prompts=["Fix the login redirect"],
            n_user_turns=1,
        )
        self.assertFalse(_is_headless_replay(cross_tz_real))

        # 2.2-second programmatic call spanning 3 whole-second ticks:
        # 10:00:00.900Z -> 10:00:03.100Z is 2.2s (< 3s).
        sub3s_fractional = SessionDigest(
            session_id="s-sub3s-frac",
            project="/repo/example",
            started_at="2026-08-01T10:00:00.900Z",
            ended_at="2026-08-01T10:00:03.100Z",
            user_prompts=["ping"],
            n_user_turns=1,
        )
        self.assertTrue(_is_headless_replay(sub3s_fractional))

        # 3.1-second real session starting late in a second must stay kept.
        over3s_fractional = SessionDigest(
            session_id="s-over3s-frac",
            project="/repo/example",
            started_at="2026-08-01T10:00:00.100Z",
            ended_at="2026-08-01T10:00:03.200Z",
            user_prompts=["Check status"],
            n_user_turns=1,
        )
        self.assertFalse(_is_headless_replay(over3s_fractional))

        # Unparseable timestamps do not crash and fall through to False.
        malformed = SessionDigest(
            session_id="s-malformed",
            project="/repo/example",
            started_at="not-a-timestamp",
            ended_at="2026-08-01T10:00:01Z",
            user_prompts=["Check status"],
            n_user_turns=1,
        )
        self.assertFalse(_is_headless_replay(malformed))

    def _write_claude_session(self, path, turns):
        """Write one Claude Code transcript; ``turns`` are (role, text) pairs.

        Records are an hour apart so the sub-3-second heuristic in
        _is_headless_replay never decides these fixtures.
        """
        self._write_jsonl(path, [
            {"type": role,
             "timestamp": f"2026-10-15T0{index + 1}:00:00Z",
             "cwd": "/repo/example",
             "sessionId": os.path.splitext(os.path.basename(path))[0],
             "message": {"role": role, "content": text}}
            for index, (role, text) in enumerate(turns)
        ])

    def test_meta_prompt_keeps_pasted_user_content(self):
        # issue #318: the desktop app delivers a pasted brief inside a tag
        # pair carrying the same id. The user typed that brief, so it is user
        # content, and dropping it left the session's follow-up as the intent.
        from skillopt_sleep.harvest import _strip_host_wrappers

        brief = ('<pasted_content id="a1b2">\n'
                 'Install tool X into a dedicated folder, pin the version.\n'
                 '</pasted_content id="a1b2">')

        self.assertFalse(_is_meta_prompt(brief))
        # the helper removes the tags only; callers strip the remainder
        self.assertEqual(
            _strip_host_wrappers(brief),
            "\nInstall tool X into a dedicated folder, pin the version.\n",
        )

    def test_literal_pasted_content_in_a_request_is_user_text(self):
        # #321 review: the wrapper is the host's only while it leads the
        # message. A request that names the tag pair literally — inline code,
        # a fenced XML example, a fixture carrying attributes — keeps it, in
        # the harvested request and in the mined intent alike.
        from skillopt_sleep.harvest import _strip_host_wrappers

        inline = ("Add a parser test for the literal inline example "
                  "`<pasted_content>LITERAL_XML_VALUE</pasted_content>`.")
        fenced = ("Add a parser test for this fenced example:\n\n```xml\n"
                  "<pasted_content>LITERAL_XML_VALUE</pasted_content>\n```")
        attributed = ('Keep `<pasted_content id="a1b2">LITERAL_XML_VALUE'
                      '</pasted_content id="a1b2">` in the fixture.')
        for text in (inline, fenced, attributed):
            self.assertEqual(_strip_host_wrappers(text), text)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "literal-session.jsonl")
            self._write_claude_session(path, [
                ("user", inline),
                ("assistant", "Plan: ..."),
                ("user", "Yes, go ahead."),
                ("assistant", "Done."),
            ])
            digest = digest_transcript(path)

        [task] = heuristic_mine([digest])
        self.assertIn("<pasted_content>LITERAL_XML_VALUE</pasted_content>", task.intent)

    def test_meta_prompt_filters_only_known_host_tags(self):
        self.assertTrue(_is_meta_prompt("<local-command-stdout>ok</local-command-stdout>"))
        self.assertTrue(_is_meta_prompt(
            "<command-message>skillopt-sleep</command-message>\n"
            "<command-name>/skillopt-sleep</command-name>"
        ))
        # VS Code Copilot Chat brackets each request's machine context the
        # same way; it is host detail, not a prompt, and must stay out
        # (tests/test_copilot_harvest.py pins the privacy boundary).
        self.assertTrue(_is_meta_prompt(
            "<environment_info>private machine context</environment_info>"
        ))
        # A wrapper the host does not own is user text, not noise: it must
        # survive the filter with its content instead of being dropped for
        # being wrapped in angle brackets, which is what lost pasted briefs.
        self.assertFalse(_is_meta_prompt("<release-notes>Ship 1.4</release-notes>"))

    def test_pasted_brief_becomes_the_mined_intent(self):
        brief = ('<pasted_content id="a1b2">\n'
                 'Install tool X into a dedicated folder, pin the version, '
                 'back up the configs first.\n'
                 '</pasted_content id="a1b2">')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pasted-session.jsonl")
            self._write_claude_session(path, [
                ("user", brief),
                ("assistant", "Plan: ..."),
                ("user", "Yes, go ahead with option A."),
                ("assistant", "Done."),
            ])
            digest = digest_transcript(path)

        [task] = heuristic_mine([digest])
        self.assertEqual(
            task.intent,
            "Install tool X into a dedicated folder, pin the version, back up the configs first.",
        )
        self.assertNotIn("pasted_content", task.intent)
        # the follow-up stays available as constraint context, not as intent
        self.assertIn("Yes, go ahead with option A.", task.context_excerpt)

    def test_session_whose_only_user_turn_is_a_pasted_brief_survives_harvest(self):
        from skillopt_sleep.harvest import harvest

        brief = ('<pasted_content id="a1b2">\nInstall tool X into a dedicated folder.\n'
                 '</pasted_content id="a1b2">')
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "projects", "-repo-example")
            os.makedirs(project_dir)
            self._write_claude_session(os.path.join(project_dir, "pasted-only.jsonl"), [
                ("user", brief),
                ("assistant", "Plan: ..."),
                ("assistant", "Done."),
            ])

            digests = harvest(os.path.join(tmp, "projects"), scope="all")

        self.assertEqual([d.session_id for d in digests], ["pasted-only"])
        self.assertEqual(digests[0].user_prompts,
                         ["Install tool X into a dedicated folder."])

    def test_system_reminder_prefix_does_not_ride_into_the_intent(self):
        request = "Yes: run the third review on range r2..abc1234 and update the report."
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reminder-prefix.jsonl")
            self._write_claude_session(path, [
                ("user", "<system-reminder>\nStatus note injected by the host app.\n"
                         f"</system-reminder>\n\n{request}"),
                ("assistant", "Running the review."),
            ])
            digest = digest_transcript(path)

        self.assertEqual(digest.user_prompts, [request])
        [task] = heuristic_mine([digest])
        self.assertEqual(task.intent, request)
        self.assertNotIn("Status note", task.intent)

    def test_host_only_transcript_does_not_take_a_session_slot(self):
        from skillopt_sleep.harvest import harvest

        # Review of #318: a record with no user intent must not be admitted
        # before the cap. It mines nothing, so admitting it turns a night into
        # zero tasks by displacing a real session with a newer host-only one.
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "projects", "-repo-example")
            os.makedirs(project_dir)
            host_only = os.path.join(project_dir, "host-note.jsonl")
            self._write_jsonl(host_only, [
                {"type": "user", "isMeta": True,
                 "timestamp": "2026-10-15T09:00:00Z",
                 "cwd": "/repo/example", "sessionId": "host-note",
                 "message": {"role": "user",
                             "content": "<local-command-stdout>ok</local-command-stdout>"}},
                {"type": "assistant", "timestamp": "2026-10-15T09:00:30Z",
                 "cwd": "/repo/example", "sessionId": "host-note",
                 "message": {"role": "assistant", "content": "Noted."}},
            ])
            real = os.path.join(project_dir, "real-task.jsonl")
            self._write_claude_session(real, [
                ("user", "Fix the failing date parser test in module B."),
                ("assistant", "Fixed."),
            ])
            os.utime(host_only, (2_000_000, 2_000_000))   # newer
            os.utime(real, (1_000_000, 1_000_000))

            digests = harvest(os.path.join(tmp, "projects"), scope="all", limit=1)

        self.assertEqual([d.session_id for d in digests], ["real-task"])

    def test_inline_code_system_reminder_example_is_user_text(self):
        # Review of #318: the user quoting a reminder inside inline code was
        # being deleted, which changed both the request and the mined intent.
        request = ("How should I escape `<system-reminder>note</system-reminder>` "
                   "inside my transcript fixture?")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "inline-example.jsonl")
            self._write_claude_session(path, [
                ("user", request),
                ("assistant", "Use html.escape()."),
            ])
            digest = digest_transcript(path)

        self.assertEqual(digest.user_prompts, [request])

    def test_fenced_system_reminder_example_is_user_text(self):
        request = ("This is what our host writes before a real request:\n"
                   "```xml\n<system-reminder>\ncontext\n</system-reminder>\n```\n"
                   "Please make the parser strip it.")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fenced-example.jsonl")
            self._write_claude_session(path, [
                ("user", request),
                ("assistant", "Will do."),
            ])
            digest = digest_transcript(path)

        self.assertEqual(digest.user_prompts, [request])

    def _claude_session_with_injected_messages(self, tmp, follow_up):
        """A Claude Code session as written to disk when a skill is loaded.

        Claude Code records the loaded skill's SKILL.md body, and messages it
        relays from other sessions, as ``role: user`` records marked
        ``isMeta: true``. The user typed neither. The skill body here uses
        words the feedback heuristic treats as a complaint ("wrong",
        "revert", "did not"), as real skill documents do.
        """
        def record(role, content, **extra):
            return {
                "type": role,
                "timestamp": "2026-09-29T03:56:20Z",
                "cwd": "/repo/example",
                "message": {"role": role, "content": content},
                **extra,
            }

        path = os.path.join(tmp, "session.jsonl")
        records = [
            record("user", "update the release notes for 1.4"),
            record("assistant", [
                {"type": "tool_use", "name": "Skill", "input": {"skill": "docs:release-notes"}},
            ]),
            record("user", [{"type": "text", "text": (
                "Base directory for this skill: /home/u/.claude/plugins/cache/m/docs/1.0.0/"
                "skills/release-notes\n\n# Release notes\n\nIf an entry is wrong, revert it."
                " A note that did not name the version is broken."
            )}], isMeta=True),
            record("user", "Another Claude session sent a message:\n<cross-session-message>"
                           "status: still failing</cross-session-message>", isMeta=True),
            record("assistant", [{"type": "text", "text": "Release notes updated."}]),
        ]
        if follow_up:
            records.append(record("user", follow_up))
        self._write_jsonl(path, records)
        return path

    def test_digest_skips_claude_injected_meta_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            digest = digest_transcript(self._claude_session_with_injected_messages(tmp, ""))

        self.assertEqual(digest.user_prompts, ["update the release notes for 1.4"])
        self.assertEqual(digest.n_user_turns, 1)
        self.assertEqual(digest.feedback_signals, [])
        # The skill is still attributed from the assistant's Skill tool call.
        self.assertEqual(digest.skills_used, ["docs:release-notes"])

    def test_injected_skill_body_does_not_decide_the_mined_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            digest = digest_transcript(
                self._claude_session_with_injected_messages(tmp, "perfect, thanks")
            )

        [task] = heuristic_mine([digest])
        self.assertEqual(task.intent, "update the release notes for 1.4")
        self.assertEqual(task.outcome, "success")
        self.assertNotIn("Base directory for this skill", task.context_excerpt)

    def test_injected_agent_marker_body_still_drops_the_session(self):
        # The plugin's own /skillopt-sleep body arrives the same way as a
        # skill body. It must still mark the session as machine-driven.
        from skillopt_sleep.harvest import harvest

        def record(content, **extra):
            return {
                "type": "user",
                "timestamp": "2026-09-29T03:56:20Z",
                "cwd": "/repo/example",
                "message": {"role": "user", "content": content},
                **extra,
            }

        with tempfile.TemporaryDirectory() as tmp:
            project_dir = os.path.join(tmp, "-repo-example")
            os.makedirs(project_dir)
            self._write_jsonl(os.path.join(project_dir, "session.jsonl"), [
                record("<command-message>skillopt-sleep</command-message>\n"
                       "<command-name>/skillopt-sleep</command-name>"),
                record([{"type": "text", "text": (
                    "Base directory for this skill: /plugins/claude-code\n\n"
                    "You are driving **SkillOpt-Sleep**: a tool that ..."
                )}], isMeta=True),
                {"type": "assistant", "timestamp": "2026-09-29T03:56:30Z",
                 "message": {"role": "assistant",
                             "content": [{"type": "text", "text": "Status: idle."}]}},
                dict(record("ok, run it tonight please"), timestamp="2026-09-29T04:10:00Z"),
            ])

            self.assertEqual(harvest(tmp, scope="all"), [])

    def test_digest_real_transcript_if_present(self):
        # uses the live machine's transcripts when available; skips otherwise
        base = os.path.expanduser("~/.claude/projects")
        if not os.path.isdir(base):
            self.skipTest("no ~/.claude/projects on this machine")
        found = None
        for root, _d, files in os.walk(base):
            for fn in files:
                if fn.endswith(".jsonl"):
                    found = os.path.join(root, fn)
                    break
            if found:
                break
        if not found:
            self.skipTest("no transcripts")
        d = digest_transcript(found)
        # may be None for empty transcripts; if not, it must have core fields
        if d is not None:
            self.assertIsInstance(d.session_id, str)
            self.assertGreaterEqual(d.n_user_turns + d.n_assistant_turns, 0)

    def _write_jsonl(self, path, records):
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

    def test_digest_codex_archived_session_sanitizes_and_skips_meta(self):
        from skillopt_sleep.harvest_codex import digest_codex_archived_session

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rollout-example.jsonl")
            self._write_jsonl(path, [
                {"type": "turn_context", "timestamp": "2026-06-12T10:00:00Z",
                 "payload": {"cwd": "/repo/Yoshi", "type": None}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:01Z",
                 "payload": {"type": "message", "role": "developer",
                             "content": [{"type": "text", "text": "do not copy"}]}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:02Z",
                 "payload": {"type": "user_message",
                             "message": "# AGENTS.md instructions for /repo/Yoshi\n"
                                        "<INSTRUCTIONS>do not keep</INSTRUCTIONS>"}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:03Z",
                 "payload": {"type": "user_message",
                             "message": "run deploy with sk-1234567890abcdef and token local-secret"}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:04Z",
                 "payload": {"type": "function_call", "name": "exec_command",
                             "arguments": "raw args should not copy"}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:05Z",
                 "payload": {"type": "function_call_output",
                             "output": "raw output should not copy"}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:06Z",
                 "payload": {"type": "agent_message", "message": "done"}},
            ])

            digest = digest_codex_archived_session(path, project="/repo/Yoshi")

        self.assertIsNotNone(digest)
        joined = "\n".join(digest.user_prompts + digest.assistant_finals)
        self.assertEqual(digest.project, "/repo/Yoshi")
        self.assertIn("[REDACTED_OPENAI_KEY]", joined)
        self.assertIn("token [REDACTED]", joined)
        self.assertIn("exec_command", digest.tools_used)
        self.assertNotIn("AGENTS.md instructions", joined)
        self.assertNotIn("do not copy", joined)
        self.assertNotIn("raw args should not copy", joined)
        self.assertNotIn("raw output should not copy", joined)

    def test_digest_cursor_transcript_redacts_and_keeps_only_message_text_and_tool_names(self):
        from skillopt_sleep.harvest_cursor import digest_cursor_transcript

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cursor-session.jsonl")
            self._write_jsonl(path, [
                {
                    "role": "user",
                    "message": {
                        "content": [{
                            "type": "text",
                            "text": (
                                "<attached_files>never-copy-attachment-metadata</attached_files>\n"
                                "<user_query>\n"
                                "Deploy with sk-1234567890abcdef and token=local-secret\n"
                                "</user_query>"
                            ),
                        }],
                    },
                },
                {
                    "role": "assistant",
                    "message": {
                        "content": [{
                            "type": "tool_use",
                            "name": "shell.execute",
                            "input": {"token": "never-copy-tool-arguments"},
                        }],
                    },
                },
                {
                    "role": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": "Deployment finished."},
                            {
                                "type": "tool_use",
                                "name": "read_file",
                                "input": {"path": "never-copy-tool-arguments"},
                            },
                        ],
                    },
                },
                {"type": "tool_result", "output": "never-copy-tool-output"},
                {"type": "turn_ended", "status": "error"},
            ])
            with open(path, "a", encoding="utf-8") as f:
                f.write("null\n")
                f.write("[]\n")
                f.write('"non-object"\n')
                f.write("{malformed jsonl record\\n")

            digest = digest_cursor_transcript(path, project="/repo/Cursor Project")

        self.assertIsNotNone(digest)
        joined = "\n".join(digest.user_prompts + digest.assistant_finals)
        self.assertEqual(digest.project, "/repo/Cursor Project")
        self.assertEqual(len(digest.user_prompts), 1)
        self.assertIn("[REDACTED_OPENAI_KEY]", joined)
        self.assertIn("token=[REDACTED]", joined)
        self.assertEqual(digest.tools_used, ["shell.execute", "read_file"])
        self.assertIn("neg:cursor_turn_error", digest.feedback_signals)
        self.assertNotIn("never-copy-tool-arguments", joined)
        self.assertNotIn("never-copy-tool-output", joined)
        self.assertNotIn("never-copy-attachment-metadata", joined)

    def test_harvest_cursor_scopes_orders_filters_mtime_and_skips_replays(self):
        from skillopt_sleep.__main__ import _cfg_from_args
        from skillopt_sleep.harvest_cursor import (
            CURSOR_REPLAY_SENTINEL,
            cursor_project_slug,
            harvest_cursor,
        )
        from skillopt_sleep.harvest_sources import harvest_for_config

        def write_cursor_session(cursor_home, project, session_id, prompt, mtime, extra_prompt=""):
            project_dir = os.path.join(
                cursor_home,
                "projects",
                cursor_project_slug(project),
            )
            path = os.path.join(
                project_dir,
                "agent-transcripts",
                session_id,
                f"{session_id}.jsonl",
            )
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(os.path.join(project_dir, ".workspace-trusted"), "w", encoding="utf-8") as f:
                json.dump({"workspacePath": project}, f)
            records = [
                {
                    "role": "user",
                    "message": {
                        "content": [{
                            "type": "text",
                            "text": f"<user_query>\n{prompt}\n</user_query>",
                        }],
                    },
                },
                {
                    "role": "assistant",
                    "message": {"content": [{"type": "text", "text": "done"}]},
                },
            ]
            if extra_prompt:
                records.extend([
                    {
                        "role": "user",
                        "message": {
                            "content": [{
                                "type": "text",
                                "text": f"<user_query>\n{extra_prompt}\n</user_query>",
                            }],
                        },
                    },
                    {
                        "role": "assistant",
                        "message": {"content": [{"type": "text", "text": "done again"}]},
                    },
                ])
            self._write_jsonl(path, records)
            os.utime(path, (mtime, mtime))
            return path

        with tempfile.TemporaryDirectory() as tmp:
            cursor_home = os.path.join(tmp, ".cursor")
            project = os.path.join(tmp, "project with spaces")
            other_project = os.path.join(tmp, "other project")
            old_time = 1_700_000_000
            new_time = old_time + 3_600
            main_path = write_cursor_session(
                cursor_home,
                project,
                "older",
                "fix the first issue",
                old_time,
            )
            subagent_path = os.path.join(os.path.dirname(main_path), "subagents", "worker.jsonl")
            os.makedirs(os.path.dirname(subagent_path), exist_ok=True)
            self._write_jsonl(subagent_path, [
                {"role": "user", "message": {"content": "machine-generated subagent task"}},
                {"role": "assistant", "message": {"content": "subagent result"}},
            ])
            write_cursor_session(cursor_home, other_project, "newer", "fix the second issue", new_time)
            write_cursor_session(
                cursor_home,
                other_project,
                "generated-replay",
                CURSOR_REPLAY_SENTINEL + "\n## CURRENT SKILL",
                new_time + 1,
                extra_prompt="continue the internal replay",
            )

            invoked = harvest_cursor(
                os.path.join(cursor_home, "projects"),
                scope="invoked",
                invoked_project=os.path.join(project, "src", "package"),
            )
            all_digests = harvest_cursor(
                os.path.join(cursor_home, "projects"),
                scope="all",
                since_iso="2023-11-14T23:00:00Z",
                limit=1,
            )

            Args = type("Args", (), {
                "project": project,
                "scope": "",
                "backend": "cursor",
                "model": "",
                "codex_path": "",
                "cursor_path": "",
                "claude_home": "",
                "codex_home": "",
                "cursor_home": cursor_home,
                "source": "cursor",
                "lookback_hours": 0,
                "edit_budget": 0,
                "max_sessions": 0,
                "max_tasks": 0,
                "target_skill_path": "",
                "preferences": "",
                "progress": False,
                "auto_adopt": False,
            })
            cfg = _cfg_from_args(Args())
            configured = harvest_for_config(cfg)

        self.assertEqual([d.session_id for d in invoked], ["older"])
        self.assertEqual([d.session_id for d in all_digests], ["newer"])
        self.assertEqual(invoked[0].project, project)
        self.assertEqual(all_digests[0].project, other_project)
        self.assertEqual([d.session_id for d in configured], ["older"])
        self.assertEqual(cfg.get("transcript_source"), "cursor")
        self.assertEqual(cfg.get("backend"), "cursor")

    def test_harvest_cursor_prefers_longest_workspace_and_falls_back_to_slug(self):
        from skillopt_sleep.harvest_cursor import cursor_project_slug, harvest_cursor

        def write_session(projects_dir, storage_name, workspace, session_id):
            project_dir = os.path.join(projects_dir, storage_name)
            path = os.path.join(project_dir, "agent-transcripts", session_id, f"{session_id}.jsonl")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._write_jsonl(path, [
                {"role": "user", "message": {"content": "please fix this project"}},
                {"role": "assistant", "message": {"content": "fixed"}},
            ])
            if workspace is not None:
                with open(os.path.join(project_dir, ".workspace-trusted"), "w", encoding="utf-8") as f:
                    json.dump(workspace, f)
            return path

        with tempfile.TemporaryDirectory() as tmp:
            projects_dir = os.path.join(tmp, ".cursor", "projects")
            parent = os.path.join(tmp, "repo")
            nested = os.path.join(parent, "packages", "app")
            write_session(projects_dir, "parent-store", {"workspacePath": parent}, "parent")
            write_session(projects_dir, "nested-store", {"workspacePath": nested}, "nested")
            fallback = os.path.join(tmp, "fallback")
            write_session(
                projects_dir,
                cursor_project_slug(fallback),
                ["invalid metadata shape"],
                "fallback",
            )
            metadata_free = os.path.join(tmp, "metadata-free")
            write_session(
                projects_dir,
                cursor_project_slug(metadata_free),
                None,
                "metadata-free",
            )
            mixed_parent = os.path.join(tmp, "mixed-parent")
            mixed_nested = os.path.join(mixed_parent, "nested")
            write_session(projects_dir, "mixed-parent-store", {"workspacePath": mixed_parent}, "mixed-parent")
            write_session(
                projects_dir,
                cursor_project_slug(mixed_nested),
                None,
                "mixed-nested",
            )

            nested_digests = harvest_cursor(
                projects_dir,
                scope="invoked",
                invoked_project=os.path.join(nested, "src"),
            )
            fallback_digests = harvest_cursor(
                projects_dir,
                scope="invoked",
                invoked_project=fallback,
            )
            metadata_free_digests = harvest_cursor(
                projects_dir,
                scope="invoked",
                invoked_project=os.path.join(metadata_free, "packages", "app"),
            )
            mixed_digests = harvest_cursor(
                projects_dir,
                scope="invoked",
                invoked_project=mixed_nested,
            )

        self.assertEqual([digest.session_id for digest in nested_digests], ["nested"])
        self.assertEqual(nested_digests[0].project, nested)
        self.assertEqual([digest.session_id for digest in fallback_digests], ["fallback"])
        self.assertEqual(fallback_digests[0].project, fallback)
        self.assertEqual(
            [digest.session_id for digest in metadata_free_digests],
            ["metadata-free"],
        )
        self.assertEqual(metadata_free_digests[0].project, metadata_free)
        self.assertEqual([digest.session_id for digest in mixed_digests], ["mixed-nested"])
        self.assertEqual(mixed_digests[0].project, mixed_nested)

    def test_harvest_cursor_does_not_cross_workspaces_on_slug_collision(self):
        from skillopt_sleep.harvest_cursor import cursor_project_slug, harvest_cursor

        with tempfile.TemporaryDirectory() as tmp:
            projects_dir = os.path.join(tmp, ".cursor", "projects")
            hyphen_workspace = os.path.join(tmp, "work", "a-b")
            nested_workspace = os.path.join(tmp, "work", "a", "b")
            os.makedirs(hyphen_workspace, exist_ok=True)
            os.makedirs(nested_workspace, exist_ok=True)

            shared_slug = cursor_project_slug(hyphen_workspace)
            self.assertEqual(shared_slug, cursor_project_slug(nested_workspace))

            project_dir = os.path.join(projects_dir, shared_slug)
            transcript = os.path.join(project_dir, "agent-transcripts", "hyphen-sess", "hyphen-sess.jsonl")
            os.makedirs(os.path.dirname(transcript), exist_ok=True)
            self._write_jsonl(transcript, [
                {"role": "user", "message": {"content": "Fix hyphenated repo issue"}},
                {"role": "assistant", "message": {"content": "Done."}},
            ])
            with open(os.path.join(project_dir, ".workspace-trusted"), "w", encoding="utf-8") as f:
                json.dump({"workspacePath": hyphen_workspace}, f)

            # Harvesting the colliding path /work/a/b (or a subdir under it) must NOT pull
            # transcripts whose .workspace-trusted explicitly names /work/a-b.
            colliding = harvest_cursor(projects_dir, scope="invoked", invoked_project=nested_workspace)
            colliding_sub = harvest_cursor(
                projects_dir,
                scope="invoked",
                invoked_project=os.path.join(nested_workspace, "sub"),
            )
            matching = harvest_cursor(projects_dir, scope="invoked", invoked_project=hyphen_workspace)

        self.assertEqual(colliding, [])
        self.assertEqual(colliding_sub, [])
        self.assertEqual([d.session_id for d in matching], ["hyphen-sess"])
        self.assertEqual(matching[0].project, hyphen_workspace)

    def test_harvest_cursor_uses_numeric_mtime_for_aware_and_local_cutoffs(self):
        from datetime import datetime, timedelta, timezone

        from skillopt_sleep.harvest_cursor import cursor_project_slug, harvest_cursor

        with tempfile.TemporaryDirectory() as tmp:
            project = os.path.join(tmp, "project")
            project_dir = os.path.join(tmp, ".cursor", "projects", cursor_project_slug(project))
            os.makedirs(project_dir)
            with open(os.path.join(project_dir, ".workspace-trusted"), "w", encoding="utf-8") as f:
                json.dump({"workspacePath": project}, f)

            cutoff = 1_700_000_000
            for session_id, modified in (("before", cutoff - 1), ("equal", cutoff), ("after", cutoff + 1)):
                path = os.path.join(
                    project_dir,
                    "agent-transcripts",
                    session_id,
                    f"{session_id}.jsonl",
                )
                os.makedirs(os.path.dirname(path), exist_ok=True)
                self._write_jsonl(path, [
                    {"role": "user", "message": {"content": f"task {session_id}"}},
                    {"role": "assistant", "message": {"content": "done"}},
                ])
                os.utime(path, (modified, modified))

            aware = datetime.fromtimestamp(cutoff, timezone(timedelta(hours=5))).isoformat()
            local = datetime.fromtimestamp(cutoff).replace(microsecond=0).isoformat()
            aware_result = harvest_cursor(projects_dir=os.path.dirname(project_dir), since_iso=aware)
            local_result = harvest_cursor(projects_dir=os.path.dirname(project_dir), since_iso=local)

        self.assertEqual([digest.session_id for digest in aware_result], ["after"])
        self.assertEqual([digest.session_id for digest in local_result], ["after"])

    def test_harvest_cursor_filters_only_exact_internal_replay_sentinel(self):
        from skillopt_sleep.harvest_cursor import CURSOR_REPLAY_SENTINEL, cursor_project_slug, harvest_cursor

        with tempfile.TemporaryDirectory() as tmp:
            project = os.path.join(tmp, "project")
            project_dir = os.path.join(tmp, ".cursor", "projects", cursor_project_slug(project))
            for session_id, prompt in (
                ("internal", CURSOR_REPLAY_SENTINEL + "\nrun replay"),
                ("real", f"Please explain what {CURSOR_REPLAY_SENTINEL} means"),
                ("grader", "You are a strict grader helping me review this response"),
                ("skill", "Please explain the ## CURRENT SKILL section"),
            ):
                path = os.path.join(project_dir, "agent-transcripts", session_id, f"{session_id}.jsonl")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                self._write_jsonl(path, [
                    {"role": "user", "message": {"content": prompt}},
                    {"role": "assistant", "message": {"content": "answer"}},
                ])

            digests = harvest_cursor(os.path.join(tmp, ".cursor", "projects"), scope="all")

        self.assertEqual(
            sorted(digest.session_id for digest in digests),
            ["grader", "real", "skill"],
        )

    def test_auto_source_keeps_existing_codex_then_claude_precedence(self):
        from skillopt_sleep.harvest_sources import harvest_for_config

        cfg = load_config(transcript_source="auto", invoked_project="/repo/project")
        expected = [SessionDigest(session_id="claude-session", project="/repo/project")]
        with mock.patch("skillopt_sleep.harvest_sources.harvest_codex", return_value=[]), \
             mock.patch("skillopt_sleep.harvest_sources.harvest", return_value=expected), \
             mock.patch("skillopt_sleep.harvest_sources.harvest_cursor") as cursor_harvest:
            self.assertEqual(harvest_for_config(cfg), expected)

        cursor_harvest.assert_not_called()

    def test_harvest_for_config_rejects_unknown_source(self):
        from skillopt_sleep.harvest_sources import SUPPORTED_SOURCES, harvest_for_config

        cfg = load_config(transcript_source="unknown_engine", invoked_project="/repo/project")
        with self.assertRaises(ValueError) as ctx:
            harvest_for_config(cfg)

        msg = str(ctx.exception)
        self.assertIn("Unknown transcript source 'unknown_engine'", msg)
        self.assertIn("Supported sources:", msg)
        for expected in SUPPORTED_SOURCES:
            self.assertIn(expected, msg)

    def test_harvest_for_config_accepts_empty_and_case_insensitive_source(self):
        from skillopt_sleep.harvest_sources import harvest_for_config

        expected = [SessionDigest(session_id="claude-session", project="/repo/project")]
        for s in ("", "claude", "CLAUDE", "Claude"):
            cfg = load_config(transcript_source=s, invoked_project="/repo/project")
            with mock.patch("skillopt_sleep.harvest_sources.harvest", return_value=expected):
                self.assertEqual(harvest_for_config(cfg), expected)

    def test_harvest_codex_filters_project_and_cli_source(self):
        from skillopt_sleep.__main__ import _cfg_from_args
        from skillopt_sleep.harvest_sources import harvest_for_config

        with tempfile.TemporaryDirectory() as tmp:
            codex_home = os.path.join(tmp, ".codex")
            sessions = os.path.join(codex_home, "archived_sessions")
            os.makedirs(sessions)
            self._write_jsonl(os.path.join(sessions, "rollout-yoshi.jsonl"), [
                {"type": "turn_context", "timestamp": "2026-06-12T10:00:00Z",
                 "payload": {"cwd": "/repo/Yoshi", "type": None}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:01Z",
                 "payload": {"type": "user_message", "message": "fix Yoshi"}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:02Z",
                 "payload": {"type": "agent_message", "message": "fixed"}},
            ])
            self._write_jsonl(os.path.join(sessions, "rollout-other.jsonl"), [
                {"type": "turn_context", "timestamp": "2026-06-12T10:00:00Z",
                 "payload": {"cwd": "/repo/Other", "type": None}},
                {"type": "response_item", "timestamp": "2026-06-12T10:00:01Z",
                 "payload": {"type": "user_message", "message": "fix Other"}},
            ])

            Args = type("Args", (), {
                "project": "/repo/Yoshi",
                "scope": "",
                "backend": "",
                "model": "",
                "codex_path": "",
                "claude_home": "",
                "codex_home": codex_home,
                "source": "codex",
                "lookback_hours": 0,
                "edit_budget": 0,
                "auto_adopt": False,
            })

            cfg = _cfg_from_args(Args())
            digests = harvest_for_config(cfg, limit=10)

        self.assertEqual(cfg.get("transcript_source"), "codex")
        self.assertEqual(len(digests), 1)
        self.assertEqual(digests[0].session_id, "rollout-yoshi")
        self.assertEqual(digests[0].user_prompts, ["fix Yoshi"])

    def test_cli_exposes_limits_progress_and_target_skill_path(self):
        from skillopt_sleep.__main__ import _cfg_from_args

        with tempfile.TemporaryDirectory() as project:
            Args = type("Args", (), {
                "project": project,
                "scope": "",
                "backend": "codex",
                "model": "",
                "codex_path": "",
                "claude_home": "",
                "codex_home": "",
                "source": "codex",
                "lookback_hours": 0,
                "edit_budget": 2,
                "max_sessions": 5,
                "max_tasks": 3,
                "target_skill_path": ".agents/skills/taste-skill/SKILL.md",
                "preferences": "Always use async/await",
                "progress": True,
                "auto_adopt": False,
            })

            cfg = _cfg_from_args(Args())

            self.assertEqual(cfg.get("backend"), "codex")
            self.assertEqual(cfg.get("preferences"), "Always use async/await")
            self.assertEqual(cfg.get("max_sessions_per_night"), 5)
            self.assertEqual(cfg.get("max_tasks_per_night"), 3)
            self.assertTrue(cfg.get("progress"))
            self.assertEqual(
                cfg.managed_skill_path(),
                os.path.abspath(os.path.join(project, ".agents/skills/taste-skill/SKILL.md")),
            )

    def test_cli_report_payload_includes_rejected_edits(self):
        from skillopt_sleep.__main__ import _report_payload

        report = SleepReport(
            night=1,
            project="/p",
            edits=[EditRecord(
                "skill", "add", "accepted rule",
                source_task_ids=["task-1"], source_session_ids=["session-1"],
            )],
            rejected_edits=[EditRecord("skill", "add", "rejected rule")],
            skill_groups=[SkillGroupReport(
                skill_name="research-skill",
                status="consolidated",
                accepted=True,
                n_tasks=3,
            )],
        )
        outcome = type("Outcome", (), {"staging_dir": "", "adopted": False})()

        payload = _report_payload(report, outcome)

        self.assertEqual(payload["n_accepted_edits"], 1)
        self.assertEqual(payload["n_rejected_edits"], 1)
        self.assertEqual(payload["edits"][0]["source_task_ids"], ["task-1"])
        self.assertEqual(payload["edits"][0]["source_session_ids"], ["session-1"])
        self.assertEqual(payload["rejected_edits"][0]["content"], "rejected rule")
        self.assertEqual(
            payload["skill_groups"][0]["skill_name"],
            "research-skill",
        )
        self.assertEqual(payload["staged_skills"], [])

    def test_tasks_file_roundtrip_and_split_assignment(self):
        from skillopt_sleep.tasks_file import load_tasks_file, make_tasks_payload, write_tasks_file

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tasks.json")
            payload = make_tasks_payload(
                [
                    TaskRecord(id="t1", project="/p", intent="configure MCP server"),
                    TaskRecord(id="t2", project="/p", intent="resolve Git conflict"),
                ],
                project="/p",
                transcript_source="codex",
                n_sessions=2,
                target_skill_path="/p/.agents/skills/yoshi-monorepo/SKILL.md",
            )

            written = write_tasks_file(path, payload)
            tasks, meta = load_tasks_file(written, holdout_fraction=0.5, seed=1)

        self.assertEqual(meta["target_skill_path"], "/p/.agents/skills/yoshi-monorepo/SKILL.md")
        self.assertEqual([t.id for t in tasks], ["t1", "t2"])
        self.assertIn("val", {t.split for t in tasks})

    def test_cfg_uses_tasks_file_target_skill_path_metadata(self):
        from skillopt_sleep.__main__ import _cfg_from_args

        Args = type("Args", (), {
            "project": "/repo/Yoshi",
            "scope": "",
            "backend": "",
            "model": "",
            "codex_path": "",
            "claude_home": "",
            "codex_home": "",
            "source": "",
            "lookback_hours": 0,
            "edit_budget": 0,
            "max_sessions": 0,
            "max_tasks": 0,
            "target_skill_path": "",
            "progress": False,
            "auto_adopt": False,
        })

        cfg = _cfg_from_args(Args(), task_meta={
            "target_skill_path": ".agents/skills/yoshi-monorepo/SKILL.md",
        })

        self.assertEqual(
            cfg.managed_skill_path(),
            os.path.abspath("/repo/Yoshi/.agents/skills/yoshi-monorepo/SKILL.md"),
        )

    def test_cmd_run_uses_tasks_file_without_harvest(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from skillopt_sleep.__main__ import cmd_run
        from skillopt_sleep.tasks_file import make_tasks_payload, write_tasks_file

        with tempfile.TemporaryDirectory() as project, tempfile.TemporaryDirectory() as home:
            target = os.path.join(project, ".agents/skills/yoshi-monorepo/SKILL.md")
            os.makedirs(os.path.dirname(target))
            with open(target, "w", encoding="utf-8") as f:
                f.write("# Yoshi Monorepo\n")
            tasks_path = os.path.join(home, "reviewed-tasks.json")
            write_tasks_file(
                tasks_path,
                make_tasks_payload(
                    [
                        TaskRecord(id="t1", project=project, intent="configure MCP server"),
                        TaskRecord(id="t2", project=project, intent="resolve Git conflict"),
                    ],
                    project=project,
                    n_sessions=2,
                    target_skill_path=target,
                ),
            )
            Args = type("Args", (), {
                "project": project,
                "scope": "",
                "backend": "mock",
                "model": "",
                "codex_path": "",
                "claude_home": os.path.join(home, ".claude"),
                "codex_home": "",
                "source": "",
                "lookback_hours": 0,
                "edit_budget": 2,
                "max_sessions": 5,
                "max_tasks": 3,
                "target_skill_path": "",
                "tasks_file": tasks_path,
                "progress": False,
                "auto_adopt": False,
                "json": True,
            })

            out = StringIO()
            with redirect_stdout(out):
                rc = cmd_run(Args(), dry=True)
            payload = json.loads(out.getvalue())

        self.assertEqual(rc, 0)
        self.assertEqual(payload["n_sessions"], 0)
        self.assertEqual(payload["n_tasks"], 2)
        self.assertEqual(payload["tasks_file"], tasks_path)

    def test_cmd_run_refuses_unreviewed_tasks_file_for_real_backend(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from skillopt_sleep.__main__ import cmd_run
        from skillopt_sleep.tasks_file import make_tasks_payload, write_tasks_file

        with tempfile.TemporaryDirectory() as project, tempfile.TemporaryDirectory() as home:
            tasks_path = os.path.join(home, "reviewed-tasks.json")
            write_tasks_file(
                tasks_path,
                make_tasks_payload(
                    [TaskRecord(id="t1", project=project, intent="configure MCP server")],
                    project=project,
                    target_skill_path=os.path.join(project, ".agents/skills/yoshi-monorepo/SKILL.md"),
                ),
            )
            Args = type("Args", (), {
                "project": project,
                "scope": "",
                "backend": "codex",
                "model": "",
                "codex_path": "",
                "claude_home": os.path.join(home, ".claude"),
                "codex_home": "",
                "source": "",
                "lookback_hours": 0,
                "edit_budget": 2,
                "max_sessions": 0,
                "max_tasks": 0,
                "target_skill_path": "",
                "tasks_file": tasks_path,
                "progress": False,
                "auto_adopt": False,
                "json": True,
            })

            err = StringIO()
            with redirect_stderr(err):
                rc = cmd_run(Args(), dry=True)

        self.assertEqual(rc, 2)
        self.assertIn("unreviewed tasks file", err.getvalue())


class TestMine(unittest.TestCase):
    def _digest(self, prompts, feedback):
        return SessionDigest(
            session_id="s1", project="/p", user_prompts=prompts,
            assistant_finals=["did stuff"], feedback_signals=feedback,
            n_user_turns=len(prompts), n_assistant_turns=1,
        )

    def test_outcome_inference(self):
        fail = heuristic_mine([self._digest(["fix the parser bug please"], ["neg:still broken"])])
        self.assertEqual(fail[0].outcome, "fail")
        ok = heuristic_mine([self._digest(["format the output"], ["pos:perfect"])])
        self.assertEqual(ok[0].outcome, "success")

    def test_split_stable_and_nonempty(self):
        tasks = assign_splits(researcher_persona(), val_fraction=0.34, seed=42)
        splits = {t.split for t in tasks}
        self.assertIn("train", splits)
        self.assertIn("val", splits)
        # stable across calls
        again = assign_splits(researcher_persona(), val_fraction=0.34, seed=42)
        self.assertEqual([t.split for t in tasks], [t.split for t in again])

    def test_dream_never_in_val_or_test(self):
        # the anti-overfitting guarantee: origin='dream' tasks only ever land in train
        real = researcher_persona()
        dream = [TaskRecord(id=f"d{i}", project="/p", intent=f"dream {i}",
                            origin="dream", derived_from="r0") for i in range(5)]
        tasks = assign_splits(real + dream, val_fraction=0.3, test_fraction=0.3, seed=7)
        for t in tasks:
            if t.origin == "dream":
                self.assertEqual(t.split, "train")
        # val and test contain ONLY real tasks
        for t in tasks:
            if t.split in ("val", "test"):
                self.assertEqual(t.origin, "real")
        # and val/test are disjoint (a task is in exactly one split)
        self.assertTrue(any(t.split == "val" for t in tasks))

    def test_target_filter_prefers_matching_skill_terms(self):
        skill = """# Yoshi Monorepo

## MCP Setup Requests
Configure Codex MCP servers from linked setup docs.

## Local Git Conflicts
Resolve local Git conflicts during merge, rebase, or cherry-pick.
"""
        tasks = [
            TaskRecord(id="ios", project="/p", intent="polish SwiftUI onboarding spacing"),
            TaskRecord(id="mcp", project="/p", intent="configure an MCP server from docs"),
            TaskRecord(id="git", project="/p", intent="resolve a local Git conflict"),
            TaskRecord(id="api", project="/p", intent="deploy the Rails API with Kamal"),
        ]

        filtered = filter_tasks_for_target(
            tasks,
            skill,
            ".agents/skills/yoshi-monorepo/SKILL.md",
        )

        self.assertEqual({t.id for t in filtered}, {"mcp", "git"})

    def test_mine_oversamples_before_target_filtering(self):
        skill = """# Yoshi Monorepo

## MCP Setup Requests
Configure Codex MCP servers.

## Local Git Conflicts
Resolve local Git conflicts.
"""
        digests = [
            self._digest(["polish SwiftUI onboarding spacing"], ["neg:missed"]),
            self._digest(["configure an MCP server from docs"], ["neg:missed"]),
            self._digest(["resolve a local Git conflict"], ["neg:missed"]),
        ]

        tasks = mine(
            digests,
            max_tasks=2,
            candidate_limit=3,
            target_skill_text=skill,
            target_skill_path=".agents/skills/yoshi-monorepo/SKILL.md",
            seed=42,
        )

        self.assertEqual({t.intent for t in tasks}, {
            "configure an MCP server from docs",
            "resolve a local Git conflict",
        })

    def test_cursor_miner_failure_is_not_swallowed(self):
        from skillopt_sleep.backend import CursorBackendError

        def failed_miner(_digests):
            raise CursorBackendError("Cursor Agent authentication failed")

        with self.assertRaises(CursorBackendError):
            mine(
                [self._digest(["configure an MCP server"], ["neg:failed"])],
                llm_miner=failed_miner,
            )


class TestConsolidateGate(unittest.TestCase):
    def test_accepts_helpful_rejects_harmful(self):
        be = MockBackend()
        tasks = assign_splits(researcher_persona(), holdout_fraction=0.34, seed=42)
        res = consolidate(be, tasks, set_learned("", []), "", edit_budget=4,
                          gate_metric="mixed", night=1)
        self.assertTrue(res.accepted)
        self.assertGreater(res.candidate_score, res.baseline_score)

    def test_consolidate_records_holdout_detail(self):
        # observability: a 0.0 night must carry per-task evidence (was empty
        # response vs failing checks?) so it is diagnosable, not a black box.
        be = MockBackend()
        tasks = assign_splits(researcher_persona(), holdout_fraction=0.34, seed=42)
        res = consolidate(be, tasks, set_learned("", []), "", edit_budget=4,
                          gate_metric="mixed", night=1)
        self.assertTrue(res.holdout_detail)  # non-empty per-task rows
        row = res.holdout_detail[0]
        for k in ("id", "hard", "soft", "response_len", "why"):
            self.assertIn(k, row)

    def test_no_op_when_already_optimal(self):
        be = MockBackend()
        tasks = assign_splits(programmer_persona(), holdout_fraction=0.34, seed=1)
        # first night learns the rule
        r1 = consolidate(be, tasks, set_learned("", []), "", edit_budget=4, night=1)
        # second night on the learned skill should find nothing to add
        r2 = consolidate(be, tasks, r1.new_skill, r1.new_memory, edit_budget=4, night=2)
        self.assertEqual(len(r2.applied_edits), 0)


class TestRuleJudge(unittest.TestCase):
    def test_section_and_regex(self):
        from skillopt_sleep.judges import score_rule_judge
        j = {"kind": "rule", "checks": [
            {"op": "section_present", "arg": "Key Risks"},
            {"op": "regex", "arg": r"[Cc]onfidence\s*[:=]"},
        ]}
        ok = "# Brief\n## Key Risks\nstuff\nConfidence: High"
        self.assertEqual(score_rule_judge(j, ok)[0], 1.0)
        self.assertEqual(score_rule_judge(j, "just an answer")[0], 0.0)

    def test_max_chars(self):
        from skillopt_sleep.judges import score_rule_judge
        j = {"checks": [{"op": "max_chars", "arg": 50}]}
        self.assertEqual(score_rule_judge(j, "x" * 10)[0], 1.0)
        self.assertEqual(score_rule_judge(j, "x" * 100)[0], 0.0)

    def test_partial_soft_score(self):
        from skillopt_sleep.judges import score_rule_judge
        j = {"checks": [
            {"op": "contains", "arg": "alpha"},
            {"op": "contains", "arg": "beta"},
        ]}
        h, s, _ = score_rule_judge(j, "only alpha here")
        self.assertEqual(h, 0.0)
        self.assertAlmostEqual(s, 0.5)


class TestGbrainLoader(unittest.TestCase):
    def test_loads_when_present(self):
        from skillopt_sleep.experiments.gbrain_bench import find_data_root, load_seed
        root = find_data_root()
        if not root:
            self.skipTest("gbrain-evals data not present")
        skill, tasks = load_seed(root, "brief-writer")
        self.assertTrue(skill)
        # gbrain held-out maps to our 'test'; benchmark pool to train/val
        self.assertTrue(any(t.split == "test" for t in tasks))
        self.assertTrue(any(t.split == "val" for t in tasks))
        self.assertTrue(all(t.reference_kind == "rule" for t in tasks))
        # the deficient skill must FAIL its own held-out (test) checks (baseline 0)
        from skillopt_sleep.judges import score_rule_judge
        ho = [t for t in tasks if t.split == "test"][0]
        self.assertEqual(score_rule_judge(ho.judge, skill)[0], 0.0)


class TestLlmMiner(unittest.TestCase):
    def test_miner_emits_checkable_tasks(self):
        # a stub backend whose _call returns canned miner JSON => deterministic
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.llm_miner import make_llm_miner

        class StubBackend(Backend):
            name = "stub"
            def _call(self, prompt, *, max_tokens=1024):
                return ('[{"intent":"write a research brief",'
                        '"checks":[{"op":"section_present","arg":"Key Risks"}],'
                        '"rubric":"has a risks section","satisfied":false}]')

        digest = SessionDigest(session_id="s1", project="/p",
                               user_prompts=["write a brief on X"],
                               assistant_finals=["a brief"], n_user_turns=1)
        miner = make_llm_miner(StubBackend())
        tasks = miner([digest])
        self.assertEqual(len(tasks), 1)
        # A shape-only judge plus a rubric now grades on outcome, not on the
        # presence of a heading an optimizer can simply add.
        self.assertEqual(tasks[0].reference_kind, "rubric")
        self.assertEqual(tasks[0].reference, "has a risks section")

    def test_miner_keeps_rule_judge_when_no_rubric_offered(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.llm_miner import make_llm_miner

        class StubBackend(Backend):
            name = "stub"

            def _call(self, prompt, *, max_tokens=1024):
                return ('[{"intent":"write a research brief",'
                        '"checks":[{"op":"contains","arg":"risk"}],'
                        '"rubric":"","satisfied":false}]')

        digest = SessionDigest(session_id="s1", project="/p",
                               user_prompts=["write a brief on X"],
                               assistant_finals=["a brief"], n_user_turns=1)
        tasks = make_llm_miner(StubBackend())([digest])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].reference_kind, "rule")
        self.assertEqual(tasks[0].judge["checks"][0]["op"], "contains")

    def test_miner_drops_uncheckable(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.llm_miner import make_llm_miner

        class EmptyBackend(Backend):
            name = "stub"
            def _call(self, prompt, *, max_tokens=1024):
                return "[]"

        digest = SessionDigest(session_id="s1", project="/p",
                               user_prompts=["chat"], n_user_turns=1)
        self.assertEqual(make_llm_miner(EmptyBackend())([digest]), [])


class TestMultiObjectiveAndPrefs(unittest.TestCase):
    def test_multi_objective_reward(self):
        from skillopt_sleep.replay import multi_objective_reward
        from skillopt_sleep.types import ReplayResult
        t = TaskRecord(id="t", project="/p", intent="x")
        expensive = [(t, ReplayResult(id="t", hard=1.0, tokens=4000, latency_ms=20000))]
        cheap = [(t, ReplayResult(id="t", hard=1.0, tokens=200, latency_ms=1000))]
        self.assertEqual(
            multi_objective_reward(expensive, w_acc=1, w_tokens=0, w_latency=0),
            multi_objective_reward(cheap, w_acc=1, w_tokens=0, w_latency=0),
        )
        re = multi_objective_reward(expensive, w_acc=1, w_tokens=1, w_latency=1)
        rc = multi_objective_reward(cheap, w_acc=1, w_tokens=1, w_latency=1)
        self.assertGreater(rc, re)

    def test_preferences_injected_into_reflect(self):
        from skillopt_sleep.backend import CliBackend
        from skillopt_sleep.types import ReplayResult
        captured = {}

        class CapBackend(CliBackend):
            name = "cap"
            def _call(self, prompt, *, max_tokens=1024):
                captured["prompt"] = prompt
                return "[]"

        be = CapBackend()
        be.preferences = "Prefer concise British English."
        t = TaskRecord(id="t", project="/p", intent="x", reference_kind="rule",
                       judge={"checks": [{"op": "contains", "arg": "z"}]})
        be.reflect([(t, ReplayResult(id="t", hard=0.0, fail_reason="failed: contains=z"))],
                   [], "skill", "", edit_budget=2, evolve_skill=True, evolve_memory=False)
        self.assertIn("British English", captured["prompt"])

    def test_reflect_does_not_receive_raw_verifier_syntax(self):
        from skillopt_sleep.backend import CliBackend
        from skillopt_sleep.types import ReplayResult

        captured = {}
        pattern = r"(?im)^\s*SKILL:\s*jyoti-prashna-util\s*$"
        description = "Route this class of request to the consultation utility."

        class CapBackend(CliBackend):
            name = "cap"

            def _call(self, prompt, *, max_tokens=1024):
                captured["prompt"] = prompt
                return "[]"

        task = TaskRecord(
            id="t",
            project="/p",
            intent="Route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )
        # No optimizer_feedback on purpose: legacy/deserialized results must be
        # projected safely from the task instead of falling back to fail_reason.
        result = ReplayResult(
            id="t",
            hard=0.0,
            response="No route declaration here.",
            fail_reason=f"failed: regex={pattern}",
        )

        CapBackend().reflect(
            [(task, result)],
            [],
            "skill",
            "",
            edit_budget=2,
            evolve_skill=True,
            evolve_memory=False,
        )

        self.assertIn(description, captured["prompt"])
        self.assertNotIn(pattern, captured["prompt"])
        self.assertNotIn("regex=", captured["prompt"])

    def test_legacy_non_rule_feedback_fails_closed(self):
        from skillopt_sleep.backend import _optimizer_feedback
        from skillopt_sleep.types import ReplayResult

        raw_evidence = "judge implementation: private-evaluator-expression"
        task = TaskRecord(
            id="t",
            project="/p",
            intent="Answer the request",
            reference_kind="rubric",
            reference="Give a helpful answer.",
        )
        result = ReplayResult(
            id="t",
            hard=0.0,
            fail_reason=raw_evidence,
            judge_rationale=raw_evidence,
        )

        feedback = _optimizer_feedback(task, result)

        self.assertNotIn(raw_evidence, feedback)
        self.assertIn("did not satisfy", feedback)

    def test_supplied_rule_feedback_is_recomputed_from_safe_description(self):
        from skillopt_sleep.backend import _optimizer_feedback
        from skillopt_sleep.types import ReplayResult

        pattern = r"(?im)^\\s*SKILL:\\s*jyoti-prashna-util\\s*$"
        description = "Route this class of request to the consultation utility."
        task = TaskRecord(
            id="t",
            project="/p",
            intent="Route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )
        result = ReplayResult(
            id="t",
            hard=0.0,
            response="No route declaration here.",
            optimizer_feedback=f"unsafe regex={pattern}",
        )

        feedback = _optimizer_feedback(task, result)

        self.assertEqual(feedback, description)
        self.assertNotIn(pattern, feedback)

    def test_replay_non_rule_feedback_is_generic_even_when_rationale_is_raw(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.replay import replay_one

        pattern = r"private-check-expression"

        class StubBackend(Backend):
            name = "stub"

            def attempt(self, task, skill, memory, sample_id=0):
                return "bad"

            def judge(self, task, response):
                return 0.0, 0.0, f"judge implementation: {pattern}"

        task = TaskRecord(
            id="t",
            project="/p",
            intent="Answer the request",
            reference_kind="rubric",
            reference="Give a helpful answer.",
        )

        result = replay_one(StubBackend(), task, "", "")

        self.assertIn(pattern, result.judge_rationale)
        self.assertNotIn(pattern, result.optimizer_feedback)
        self.assertIn("did not satisfy", result.optimizer_feedback)

    def test_openclaw_reflect_uses_only_optimizer_feedback(self):
        import importlib.util
        from pathlib import Path

        from skillopt_sleep.types import ReplayResult

        backend_path = (
            Path(__file__).resolve().parents[1]
            / "plugins"
            / "openclaw"
            / "skillopt_sleep_openclaw.py"
        )
        spec = importlib.util.spec_from_file_location(
            "skillopt_sleep_openclaw_feedback_test", backend_path
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        pattern = r"(?im)^\s*SKILL:\s*jyoti-prashna-util\s*$"
        description = "Route this class of request to the consultation utility."
        task = TaskRecord(
            id="t",
            project="/p",
            intent="Route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )
        failure = ReplayResult(
            id="t",
            hard=0.0,
            response="No route declaration here.",
            fail_reason=f"failed: regex={pattern}",
            judge_rationale=f"failed: regex={pattern}",
        )
        success = ReplayResult(
            id="t",
            hard=1.0,
            response="good",
            judge_rationale=f"all checks passed: regex={pattern}",
        )

        with mock.patch.object(module, "_chat", return_value='{"edits": []}') as chat:
            module.OpenClawDeepSeekBackend().reflect(
                [(task, failure)],
                [(task, success)],
                "skill",
                "",
                edit_budget=2,
                evolve_skill=True,
                evolve_memory=False,
            )

        messages = chat.call_args.args[0]
        optimizer_prompt = "\n".join(message["content"] for message in messages)
        self.assertIn(description, optimizer_prompt)
        self.assertNotIn(pattern, optimizer_prompt)
        self.assertNotIn("regex=", optimizer_prompt)

    def test_reflect_records_last_raw(self):
        # the optimizer's raw reply must be retained so a no-edits night is
        # diagnosable (empty/non-JSON reflect vs genuinely no failures).
        from skillopt_sleep.backend import CliBackend
        from skillopt_sleep.types import ReplayResult

        class CapBackend(CliBackend):
            name = "cap"
            def _call(self, prompt, *, max_tokens=1024):
                return '[{"op":"add","content":"a learned rule","rationale":"x"}]'

        be = CapBackend()
        t = TaskRecord(id="t", project="/p", intent="x", reference_kind="rule",
                       judge={"checks": [{"op": "contains", "arg": "z"}]})
        be.reflect([(t, ReplayResult(id="t", hard=0.0, fail_reason="failed: contains=z"))],
                   [], "skill", "", edit_budget=2, evolve_skill=True, evolve_memory=False)
        self.assertIn("a learned rule", be.last_reflect_raw)

    def test_replay_records_cost(self):
        from skillopt_sleep.backend import MockBackend
        from skillopt_sleep.replay import replay_one
        t = TaskRecord(id="t", project="/p", intent="hello world",
                       reference_kind="exact", reference="hi")
        r = replay_one(MockBackend(), t, "some skill text", "")
        self.assertGreater(r.tokens, 0)
        self.assertGreaterEqual(r.latency_ms, 0.0)

    def test_replay_keeps_raw_evidence_separate_from_optimizer_feedback(self):
        from skillopt_sleep.backend import MockBackend
        from skillopt_sleep.replay import replay_one

        pattern = r"(?im)^\s*SKILL:\s*jyoti-prashna-util\s*$"
        description = "Route this class of request to the consultation utility."
        task = TaskRecord(
            id="t",
            project="/p",
            intent="Route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )

        result = replay_one(MockBackend(), task, "", "")
        serialized = result.to_dict()

        self.assertIn(pattern, result.fail_reason)
        self.assertIn(pattern, result.judge_rationale)
        self.assertEqual(result.optimizer_feedback, description)
        self.assertIn(pattern, serialized["fail_reason"])
        self.assertNotIn(pattern, serialized["optimizer_feedback"])


class TestCodexBackend(unittest.TestCase):
    def test_codex_cli_backend_runs_exec_in_project_dir(self):
        from skillopt_sleep.backend import CodexCliBackend

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            out_path = cmd[cmd.index("-o") + 1]
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("ok")

            class Proc:
                returncode = 0
                stdout = ""
                stderr = ""

            return Proc()

        with tempfile.TemporaryDirectory() as project:
            expected_project = os.path.abspath(project)
            backend = CodexCliBackend(codex_path="codex", project_dir=project)

            with mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run):
                self.assertEqual(backend._call("hello"), "ok")

            self.assertEqual(len(calls), 1)
            cmd, kwargs = calls[0]
            self.assertEqual(kwargs["cwd"], expected_project)
            self.assertIn("-C", cmd)
            self.assertEqual(cmd[cmd.index("-C") + 1], expected_project)

    def test_codex_call_retries_transient_failure_not_silent_zero(self):
        """A transient timeout must be RETRIED, not silently returned as "" — an
        empty reply scores 0 on every judge and zeroes the held-out baseline,
        making a flaky backend look identical to 'nothing to learn'."""
        import subprocess as _sp

        from skillopt_sleep.backend import CodexCliBackend

        calls = {"n": 0}

        def fake_run(cmd, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _sp.TimeoutExpired(cmd, kwargs.get("timeout", 1))
            out_path = cmd[cmd.index("-o") + 1]
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("real answer")

            class Proc:
                returncode = 0
                stdout = ""
                stderr = ""

            return Proc()

        backend = CodexCliBackend(codex_path="codex")
        with mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run), \
             mock.patch("time.sleep", lambda *_a, **_k: None):
            out = backend._call("hello")
        self.assertEqual(out, "real answer")     # recovered on retry
        self.assertGreaterEqual(calls["n"], 2)   # proves it did not silently return "" once

    def test_codex_auth_error_surfaces_not_scored_as_response(self):
        """An auth 401 must become a clear last_call_error + EMPTY response (not the
        9k-char error text scored as a 0 'answer'), and must NOT be retried — the
        exact failure that silently stalled learning (refresh_token_reused)."""
        from skillopt_sleep.backend import CodexCliBackend

        calls = {"n": 0}

        def fake_run(cmd, **kwargs):
            calls["n"] += 1
            out_path = cmd[cmd.index("-o") + 1]
            open(out_path, "w").close()  # empty output file (codex wrote nothing)

            class Proc:
                returncode = 1
                stdout = ""
                stderr = "ERROR codex_core::auth: 401 Unauthorized: refresh_token_reused"

            return Proc()

        be = CodexCliBackend(codex_path="codex")
        with mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run), \
             mock.patch("time.sleep", lambda *_a, **_k: None):
            out = be._call("hi")
        self.assertEqual(out, "")                                   # NOT the error text
        self.assertIn("refresh_token_reused", be.last_call_error)   # surfaced for the operator
        self.assertEqual(calls["n"], 1)                             # failed fast, no wasted retries

    def test_codex_attempt_with_tools_surfaces_error_not_silent(self):
        """A failed tool-rollout (non-zero codex exec) on the tool path must set
        last_call_error and return an empty response — not a silent empty->0 the
        diagnostics can't see (the gap a _call-only fix would otherwise leave)."""
        from skillopt_sleep.backend import CodexCliBackend

        def fake_run(cmd, **kwargs):
            class Proc:
                returncode = 1
                stdout = ""
                stderr = "ERROR codex_core::auth: 401 Unauthorized: refresh_token_reused"
            return Proc()  # writes nothing to out_path -> empty response

        be = CodexCliBackend(codex_path="codex")
        task = TaskRecord(id="t", project="/p", intent="answer the question",
                          reference_kind="rule",
                          judge={"checks": [{"op": "tool_called", "arg": "search"}]})
        with mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run):
            resp, called = be.attempt_with_tools(task, "", "", ["search"])
        self.assertEqual(resp, "")                     # no leaked error text as a "response"
        self.assertIn("exited 1", be.last_call_error)  # failure surfaced for diagnostics
        self.assertEqual(called, [])                   # no tool actually ran

    def test_codex_resolve_path_windows(self):
        from skillopt_sleep.backend import resolve_codex_path
        with mock.patch("sys.platform", "win32"), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch.dict("os.environ", {
                 "APPDATA": r"C:\Users\Sparsh\AppData\Roaming",
                 "USERPROFILE": r"C:\Users\Sparsh",
                 "NVM_HOME": r"C:\Users\Sparsh\nvm"
             }), \
             mock.patch("os.path.exists", return_value=True):
            path = resolve_codex_path("")
            self.assertEqual(path, r"C:\Users\Sparsh\AppData\Roaming\npm\codex.cmd")

    def test_codex_attempt_with_tools_windows(self):
        from skillopt_sleep.backend import CodexCliBackend
        be = CodexCliBackend(codex_path="codex")
        task = TaskRecord(id="t", project="/p", intent="answer the question",
                          reference_kind="rule",
                          judge={"checks": [{"op": "tool_called", "arg": "search"}]})
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            class Proc:
                returncode = 0
                stdout = ""
                stderr = ""
            return Proc()

        with mock.patch("os.name", "nt"), \
             mock.patch("shutil.rmtree"), \
             mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run):
            orig_mkdtemp = tempfile.mkdtemp
            temp_dirs = []
            def fake_mkdtemp(*args, **kwargs):
                d = orig_mkdtemp(*args, **kwargs)
                temp_dirs.append(d)
                return d
            with mock.patch("tempfile.mkdtemp", side_effect=fake_mkdtemp):
                be.attempt_with_tools(task, "", "", ["search"])

            self.assertEqual(len(temp_dirs), 1)
            work_dir = temp_dirs[0]
            shim_path = os.path.join(work_dir, "search.cmd")
            try:
                self.assertTrue(os.path.exists(shim_path))
                with open(shim_path, "r") as f:
                    content = f.read()
                self.assertIn("@echo off", content)
                self.assertIn("%~n0", content)
            finally:
                import shutil
                shutil.rmtree(work_dir, ignore_errors=True)



class TestMultiRolloutAndBudget(unittest.TestCase):
    def test_rolloutset_stats(self):
        from skillopt_sleep.rollout import RolloutSet
        from skillopt_sleep.types import ReplayResult
        rs = RolloutSet(task=TaskRecord(id="t", project="/p", intent="x"),
                        attempts=[ReplayResult(id="t", hard=1.0),
                                  ReplayResult(id="t", hard=0.0),
                                  ReplayResult(id="t", hard=1.0)])
        self.assertEqual(rs.best.hard, 1.0)
        self.assertEqual(rs.worst.hard, 0.0)
        self.assertEqual(rs.spread, 1.0)
        self.assertAlmostEqual(rs.pass_rate, 2 / 3)

    def test_budget_exhaustion_and_plan(self):
        from skillopt_sleep.budget import Budget, plan_depth
        clock = [0.0]
        b = Budget(max_tokens=1000)
        b.start(lambda: clock[0], tokens_now=0)
        self.assertFalse(b.exhausted(tokens_now=500, clock_fn=lambda: clock[0]))
        self.assertTrue(b.exhausted(tokens_now=1000, clock_fn=lambda: clock[0]))
        self.assertEqual(plan_depth(Budget(), n_tasks=5, default_nights=2, default_k=1), (2, 1))
        nights, k = plan_depth(Budget(max_tokens=100_000), n_tasks=5)
        self.assertGreaterEqual(nights, 1)
        self.assertGreaterEqual(k, 1)

    def test_contrastive_reflect_with_stub(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.rollout import RolloutSet, contrastive_reflect
        from skillopt_sleep.types import ReplayResult

        class StubBackend(Backend):
            name = "stub"
            def _call(self, prompt, *, max_tokens=1024):
                return '[{"op":"add","content":"always do the good thing","rationale":"good passed"}]'

        rs = RolloutSet(task=TaskRecord(id="t", project="/p", intent="x"),
                        attempts=[ReplayResult(id="t", hard=1.0, response="good"),
                                  ReplayResult(id="t", hard=0.0, response="bad")])
        edits = contrastive_reflect(StubBackend(), [rs], "skill", "")
        self.assertEqual(len(edits), 1)
        self.assertIn("good thing", edits[0].content)

    def test_contrastive_reflect_hides_raw_verifier_syntax(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.rollout import RolloutSet, contrastive_reflect
        from skillopt_sleep.types import ReplayResult

        captured = {}
        pattern = r"(?im)^\s*SKILL:\s*jyoti-prashna-util\s*$"
        description = "Route this class of request to the consultation utility."

        class StubBackend(Backend):
            name = "stub"

            def _call(self, prompt, *, max_tokens=1024):
                captured["prompt"] = prompt
                return "[]"

        task = TaskRecord(
            id="t",
            project="/p",
            intent="route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )
        rs = RolloutSet(
            task=task,
            attempts=[
                ReplayResult(id="t", hard=1.0, response="good"),
                ReplayResult(
                    id="t",
                    hard=0.0,
                    response="bad",
                    fail_reason=f"failed: regex={pattern}",
                ),
            ],
        )

        contrastive_reflect(StubBackend(), [rs], "skill", "")

        self.assertIn(description, captured["prompt"])
        self.assertNotIn(pattern, captured["prompt"])
        self.assertNotIn("regex=", captured["prompt"])


class TestSlowUpdate(unittest.TestCase):
    def test_protected_field_roundtrip(self):
        from skillopt_sleep.slow_update import (
            SLOW_UPDATE_END,
            SLOW_UPDATE_START,
            extract_slow_field,
            has_slow_field,
            replace_slow_field,
        )
        base = "# skill\nkeep me\n"
        doc = replace_slow_field(base, "durable lesson A")
        self.assertTrue(has_slow_field(doc))
        self.assertIn("keep me", doc)
        self.assertEqual(extract_slow_field(doc), "durable lesson A")
        # replacing keeps exactly one block and preserves hand-written text
        doc2 = replace_slow_field(doc, "durable lesson B")
        self.assertEqual(doc2.count(SLOW_UPDATE_START), 1)
        self.assertEqual(doc2.count(SLOW_UPDATE_END), 1)
        self.assertEqual(extract_slow_field(doc2), "durable lesson B")
        self.assertIn("keep me", doc2)

    def test_run_slow_update_with_stub_backend(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.slow_update import run_slow_update
        from skillopt_sleep.types import ReplayResult

        class StubBackend(Backend):
            name = "stub"
            def _call(self, prompt, *, max_tokens=1024):
                return '{"guidance": "- keep doing X\\n- avoid regression Y"}'

        t = TaskRecord(id="t1", project="/p", intent="do thing")
        prev = [(t, ReplayResult(id="t1", hard=0.0))]  # was failing
        curr = [(t, ReplayResult(id="t1", hard=1.0))]  # now passing (improved)
        out = run_slow_update(StubBackend(), prev_skill="s0", curr_skill="s1",
                              prev_pairs=prev, curr_pairs=curr)
        # improvements alone with no regression/persistent-fail and no prior text -> None
        self.assertIsNone(out)
        # a regression triggers guidance
        prev2 = [(t, ReplayResult(id="t1", hard=1.0))]
        curr2 = [(t, ReplayResult(id="t1", hard=0.0))]
        out2 = run_slow_update(StubBackend(), prev_skill="s0", curr_skill="s1",
                               prev_pairs=prev2, curr_pairs=curr2)
        self.assertIn("keep doing X", out2)

    def test_slow_update_hides_raw_verifier_syntax(self):
        from skillopt_sleep.backend import Backend
        from skillopt_sleep.slow_update import run_slow_update
        from skillopt_sleep.types import ReplayResult

        captured = {}
        pattern = r"(?im)^\s*SKILL:\s*jyoti-prashna-util\s*$"
        description = "Route this class of request to the consultation utility."

        class StubBackend(Backend):
            name = "stub"

            def _call(self, prompt, *, max_tokens=1024):
                captured["prompt"] = prompt
                return '{"guidance": "keep routing consultation requests"}'

        task = TaskRecord(
            id="t",
            project="/p",
            intent="route a consultation request",
            reference_kind="rule",
            judge={
                "checks": [
                    {"op": "regex", "arg": pattern, "description": description}
                ]
            },
        )
        previous = [(task, ReplayResult(id="t", hard=1.0))]
        current = [
            (
                task,
                ReplayResult(
                    id="t",
                    hard=0.0,
                    response="bad",
                    fail_reason=f"failed: regex={pattern}",
                ),
            )
        ]

        run_slow_update(
            StubBackend(),
            prev_skill="s0",
            curr_skill="s1",
            prev_pairs=previous,
            curr_pairs=current,
        )

        self.assertIn(description, captured["prompt"])
        self.assertNotIn(pattern, captured["prompt"])
        self.assertNotIn("regex=", captured["prompt"])


class TestToolLoop(unittest.TestCase):
    def test_tool_called_judge_via_replay(self):
        from skillopt_sleep.backend import MockBackend
        from skillopt_sleep.memory import set_learned
        from skillopt_sleep.replay import _required_tools, replay_one

        task = TaskRecord(
            id="qa1", project="/p", intent="answer the question",
            reference_kind="rule",
            judge={"kind": "rule", "checks": [{"op": "tool_called", "arg": "search"}]},
        )
        self.assertEqual(_required_tools(task), ["search"])
        be = MockBackend()
        # deficient skill: no instruction to search -> tool not called -> hard 0
        deficient = "Answer from memory. Do NOT use tools."
        r0 = replay_one(be, task, deficient, "")
        self.assertEqual(r0.hard, 0.0)
        self.assertEqual(r0.tools_called, [])
        # learned rule to use ./search -> tool called -> hard 1
        learned = set_learned(deficient, ["Before answering you MUST run ./search first."])
        r1 = replay_one(be, task, learned, "")
        self.assertEqual(r1.hard, 1.0)
        self.assertEqual(r1.tools_called, ["search"])


class TestFullCycleAndAdopt(unittest.TestCase):
    def test_cycle_stage_then_adopt_with_backup(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=os.path.join(home, ".claude"),
                managed_skill_name="skillopt-sleep-learned",
                auto_adopt=False,
            )
            # seed a known persona so we don't depend on ~/.claude
            tasks = assign_splits(researcher_persona(), holdout_fraction=0.34, seed=42)

            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)
            self.assertTrue(outcome.report.accepted)
            self.assertTrue(os.path.isdir(outcome.staging_dir))
            self.assertTrue(os.path.exists(os.path.join(outcome.staging_dir, "report.md")))

            # nothing live touched yet
            live_skill = cfg.managed_skill_path()
            self.assertFalse(os.path.exists(live_skill))

            # adopt -> live file created, backup dir exists
            updated = adopt(outcome.staging_dir)
            self.assertTrue(any("SKILL.md" in p for p in updated))
            self.assertTrue(os.path.exists(live_skill))
            with open(live_skill) as f:
                self.assertIn("answer", f.read().lower())

    def test_first_night_can_be_adopted_without_a_skills_directory(self):
        from skillopt_sleep.state import SleepState

        for auto_adopt in (False, True):
            with self.subTest(auto_adopt=auto_adopt), \
                    tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
                cfg = load_config(
                    invoked_project=proj, projects="invoked", backend="mock",
                    claude_home=os.path.join(home, ".claude"),
                    auto_adopt=auto_adopt,
                )
                tasks = assign_splits(researcher_persona(), holdout_fraction=0.34, seed=42)
                self.assertFalse(os.path.exists(cfg.skills_dir))

                outcome = run_sleep_cycle(cfg, seed_tasks=tasks)
                if not auto_adopt:
                    adopt(outcome.staging_dir, cfg=cfg)

                self.assertTrue(os.path.isfile(cfg.managed_skill_path()))
                self.assertEqual(SleepState.load(cfg.state_path).night, 1)

    def test_cycle_can_target_repo_scoped_skill_path(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            target = os.path.realpath(
                os.path.abspath(os.path.join(proj, ".agents/skills/taste-skill/SKILL.md"))
            )
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=os.path.join(home, ".claude"),
                target_skill_path=target,
                auto_adopt=False,
            )
            tasks = assign_splits(programmer_persona(), holdout_fraction=0.34, seed=42)

            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)

            self.assertTrue(outcome.report.accepted)
            manifest_path = os.path.join(outcome.staging_dir, "manifest.json")
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["live_skill_path"], target)
            self.assertEqual(manifest["legacy"]["skill"]["live_sha256"], "")
            self.assertEqual(
                manifest["legacy"]["skill"]["live_realpath"],
                os.path.realpath(target),
            )
            self.assertFalse(os.path.exists(target))

            updated = adopt(outcome.staging_dir)

            self.assertIn(target, updated)
            self.assertTrue(os.path.exists(target))

    def test_cycle_pins_the_exact_managed_skill_and_memory_bytes_it_read(self):
        from skillopt_sleep.consolidate import ConsolidationResult

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            target = os.path.join(proj, ".agents", "skills", "taste", "SKILL.md")
            memory_path = os.path.join(proj, "CLAUDE.md")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            skill_bytes = b"# managed baseline\nrule\n"
            memory_bytes = b"# memory baseline\npreference\n"
            with open(target, "wb") as handle:
                handle.write(skill_bytes)
            with open(memory_path, "wb") as handle:
                handle.write(memory_bytes)
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=os.path.join(home, ".claude"),
                target_skill_path=target,
                auto_adopt=False,
            )
            tasks = assign_splits(
                researcher_persona(),
                holdout_fraction=0.34,
                seed=42,
            )
            result = ConsolidationResult(
                accepted=True,
                gate_action="accept_new_best",
                baseline_score=0.1,
                candidate_score=0.2,
                new_skill="# managed proposal\n",
                new_memory="# memory proposal\n",
                applied_edits=[],
                rejected_edits=[],
                holdout_baseline=0.1,
                holdout_candidate=0.2,
            )

            with mock.patch(
                "skillopt_sleep.cycle.dream_consolidate",
                return_value=result,
            ):
                outcome = run_sleep_cycle(cfg, seed_tasks=tasks)

            with open(
                os.path.join(outcome.staging_dir, "manifest.json"),
                encoding="utf-8",
            ) as handle:
                manifest = json.load(handle)
            skill_row = manifest["legacy"]["skill"]
            memory_row = manifest["legacy"]["memory"]
            self.assertEqual(
                skill_row["live_sha256"],
                hashlib.sha256(skill_bytes).hexdigest(),
            )
            self.assertEqual(
                memory_row["live_sha256"],
                hashlib.sha256(memory_bytes).hexdigest(),
            )
            self.assertEqual(skill_row["live_realpath"], os.path.realpath(target))
            self.assertEqual(
                memory_row["live_realpath"],
                os.path.realpath(memory_path),
            )

    def _assert_only_changed_documents_are_staged(
        self, new_skill, new_memory, expect_skill, expect_memory
    ):
        from skillopt_sleep.consolidate import ConsolidationResult

        skill = "# managed baseline\nrule\n"
        memory = "# memory baseline\npreference\n"
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            target = os.path.join(proj, ".agents", "skills", "taste", "SKILL.md")
            memory_path = os.path.join(proj, "CLAUDE.md")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                handle.write(skill)
            with open(memory_path, "w", encoding="utf-8") as handle:
                handle.write(memory)
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=os.path.join(home, ".claude"),
                target_skill_path=target,
                auto_adopt=False,
            )
            applied = []
            if new_skill != skill:
                applied.append(EditRecord("skill", "add", "sharpened rule"))
            if new_memory != memory:
                applied.append(EditRecord("memory", "add", "learned preference"))
            result = ConsolidationResult(
                accepted=True,
                gate_action="accept_new_best",
                baseline_score=0.1,
                candidate_score=0.2,
                new_skill=new_skill,
                new_memory=new_memory,
                applied_edits=applied,
                rejected_edits=[],
                holdout_baseline=0.1,
                holdout_candidate=0.2,
            )
            tasks = assign_splits(
                researcher_persona(), holdout_fraction=0.34, seed=42
            )

            with mock.patch(
                "skillopt_sleep.cycle.dream_consolidate",
                return_value=result,
            ):
                outcome = run_sleep_cycle(cfg, seed_tasks=tasks)

            # Staging never edits the live documents; adoption stays explicit.
            with open(target, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), skill)
            with open(memory_path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), memory)

            with open(
                os.path.join(outcome.staging_dir, "manifest.json"),
                encoding="utf-8",
            ) as handle:
                manifest = json.load(handle)
            # Manifest flags and artifact presence have to agree; a flag without
            # its file (or a file without its flag) would break adoption.
            self.assertEqual(manifest["has_managed_skill"], expect_skill)
            self.assertEqual(manifest["has_managed_memory"], expect_memory)
            self.assertEqual(
                os.path.exists(
                    os.path.join(outcome.staging_dir, "proposed_SKILL.md")
                ),
                expect_skill,
            )
            self.assertEqual(
                os.path.exists(
                    os.path.join(outcome.staging_dir, "proposed_CLAUDE.md")
                ),
                expect_memory,
            )

    def test_cycle_stages_only_documents_that_changed(self):
        # The staging contract is byte/text equality, not semantic or whitespace
        # normalized comparison: an accepted cycle proposes a document only when it
        # actually rewrote it. Covered for every shape an accepted result can take,
        # so a symmetric regression on the skill side cannot hide behind the
        # memory-only case.
        skill = "# managed baseline\nrule\n"
        memory = "# memory baseline\npreference\n"
        new_skill = skill + "prefer the shortest reproduction\n"
        new_memory = memory + "learned preference\n"
        cases = (
            ("neither_changed", skill, memory, False, False),
            ("skill_only", new_skill, memory, True, False),
            ("memory_only", skill, new_memory, False, True),
            ("both_changed", new_skill, new_memory, True, True),
            # Whitespace-only is a real change under a byte-equality contract, so it
            # is a positive case. If this ever fails, the comparison has started
            # normalizing and the documented contract has silently moved.
            ("whitespace_only_skill", skill + "\n", memory, True, False),
            ("whitespace_only_memory", skill, memory + "  \n", False, True),
        )
        for name, candidate_skill, candidate_memory, expect_skill, expect_memory in cases:
            with self.subTest(case=name):
                self._assert_only_changed_documents_are_staged(
                    candidate_skill,
                    candidate_memory,
                    expect_skill,
                    expect_memory,
                )

    def test_managed_skill_change_during_consolidation_refuses_the_night(self):
        from skillopt_sleep.consolidate import ConsolidationResult
        from skillopt_sleep.staging import StagingError, latest_staging

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            target = os.path.join(proj, ".agents", "skills", "taste", "SKILL.md")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as handle:
                handle.write("# baseline v1\n")
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=os.path.join(home, ".claude"),
                target_skill_path=target,
                auto_adopt=False,
            )
            tasks = assign_splits(
                researcher_persona(),
                holdout_fraction=0.34,
                seed=42,
            )
            result = ConsolidationResult(
                accepted=True,
                gate_action="accept_new_best",
                baseline_score=0.1,
                candidate_score=0.2,
                new_skill="# proposal derived from v1\n",
                new_memory="",
                applied_edits=[],
                rejected_edits=[],
                holdout_baseline=0.1,
                holdout_candidate=0.2,
            )

            def _edit_live_after_read(*args, **kwargs):
                with open(target, "w", encoding="utf-8") as handle:
                    handle.write("# concurrent human edit\n")
                return result

            with mock.patch(
                "skillopt_sleep.cycle.dream_consolidate",
                side_effect=_edit_live_after_read,
            ), self.assertRaisesRegex(StagingError, "changed during consolidation"):
                run_sleep_cycle(cfg, seed_tasks=tasks)

            with open(target, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "# concurrent human edit\n")
            self.assertIsNone(latest_staging(proj))

    def test_invalid_utf8_managed_skill_is_not_treated_as_an_empty_baseline(self):
        from skillopt_sleep.staging import StagingError

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            target = os.path.join(proj, ".agents", "skills", "taste", "SKILL.md")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as handle:
                handle.write(b"\xff\xfe\x00not-utf8")
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=os.path.join(home, ".claude"),
                target_skill_path=target,
                auto_adopt=False,
            )
            tasks = assign_splits(
                researcher_persona(),
                holdout_fraction=0.34,
                seed=42,
            )

            with self.assertRaisesRegex(StagingError, "not valid UTF-8"):
                run_sleep_cycle(cfg, seed_tasks=tasks)


class TestGetBackend(unittest.TestCase):
    """Validation and resolution tests for get_backend() and build_backend()."""

    def test_mock_backend_default(self):
        from skillopt_sleep.backend import MockBackend, get_backend
        self.assertIsInstance(get_backend("mock"), MockBackend)
        self.assertIsInstance(get_backend(""), MockBackend)
        self.assertIsInstance(get_backend(None), MockBackend)
        self.assertIsInstance(get_backend("  "), MockBackend)

    def test_unknown_backend_raises_value_error(self):
        from skillopt_sleep.backend import get_backend
        with self.assertRaisesRegex(ValueError, "Unknown backend: 'unknown'"):
            get_backend("unknown")
        with self.assertRaisesRegex(ValueError, "Unknown backend: 'claud'"):
            get_backend("claud")

    def test_build_backend_rejects_unknown(self):
        from skillopt_sleep.backend import build_backend
        with self.assertRaisesRegex(ValueError, "Unknown backend: 'nonexistent'"):
            build_backend(backend="nonexistent")
        with self.assertRaisesRegex(ValueError, "Unknown backend: 'invalid_tgt'"):
            build_backend(target_backend="invalid_tgt")
        with self.assertRaisesRegex(ValueError, "Unknown backend: 'invalid_opt'"):
            build_backend(optimizer_backend="invalid_opt")


class TestCopilotBackend(unittest.TestCase):
    """Pure-logic tests for CopilotCliBackend — no `copilot` CLI required."""

    def test_alias_resolution(self):
        from skillopt_sleep.backend import CopilotCliBackend, get_backend
        for name in ("copilot", "github_copilot", "copilot_cli", "gh_copilot"):
            self.assertIsInstance(get_backend(name), CopilotCliBackend, name)

    def test_parse_jsonl_concatenates_assistant_messages(self):
        from skillopt_sleep.backend import CopilotCliBackend
        raw = "\n".join([
            '{"type":"session.info","data":{}}',
            '{"type":"assistant.message","data":{"content":"hello"}}',
            'not-json-noise',
            '{"type":"user.message","data":{"content":"ignored"}}',
            '{"type":"assistant.message","data":{"content":"world"}}',
        ])
        self.assertEqual(CopilotCliBackend._parse_jsonl_response(raw), "hello\nworld")

    def test_parse_jsonl_ignores_non_assistant_and_blank(self):
        from skillopt_sleep.backend import CopilotCliBackend
        self.assertEqual(CopilotCliBackend._parse_jsonl_response(""), "")
        self.assertEqual(
            CopilotCliBackend._parse_jsonl_response('{"type":"result","data":{"content":"x"}}'),
            "",
        )
        # assistant.message with empty/missing content contributes nothing
        self.assertEqual(
            CopilotCliBackend._parse_jsonl_response(
                '{"type":"assistant.message","data":{"content":""}}\n'
                '{"type":"assistant.message","data":{}}'
            ),
            "",
        )

    def test_parse_jsonl_ignores_excessively_nested_json(self):
        from skillopt_sleep.backend import CopilotCliBackend
        nested = "[" * 2000 + "0" + "]" * 2000
        raw = '{"type":"assistant.message","data":' + nested + "}"
        self.assertEqual(CopilotCliBackend._parse_jsonl_response(raw), "")

    def test_parse_jsonl_ignores_oversized_integer(self):
        from skillopt_sleep.backend import CopilotCliBackend
        raw = '{"type":"assistant.message","data":' + "9" * 5000 + "}"
        self.assertEqual(CopilotCliBackend._parse_jsonl_response(raw), "")

    def test_parse_jsonl_skips_non_dict_data_without_losing_stream(self):
        # A malformed event must cost only its own line: the surrounding
        # assistant.message events still have to reach the caller. Mirrors
        # tests/test_copilot_exec_backend.py for the research-package copy.
        from skillopt_sleep.backend import CopilotCliBackend
        for bad in ('"text"', "5", "[1,2]", "true"):
            raw = "\n".join([
                '{"type":"assistant.message","data":{"content":"first"}}',
                '{"type":"assistant.message","data":' + bad + "}",
                '{"type":"assistant.message","data":{"content":"second"}}',
            ])
            with self.subTest(data=bad):
                self.assertEqual(
                    CopilotCliBackend._parse_jsonl_response(raw), "first\nsecond"
                )

    def test_parse_jsonl_ignores_non_object_top_level(self):
        from skillopt_sleep.backend import CopilotCliBackend
        self.assertEqual(CopilotCliBackend._parse_jsonl_response("[]\nnull\n"), "")

    def test_isolated_home_by_default(self):
        from skillopt_sleep.backend import CopilotCliBackend
        be = CopilotCliBackend()
        self.assertFalse(be.full_env)
        self.assertTrue(be.copilot_home)  # an isolated COPILOT_HOME is set

    def test_full_env_opt_out(self):
        from skillopt_sleep.backend import CopilotCliBackend
        prev = os.environ.get("SKILLOPT_SLEEP_COPILOT_FULL_ENV")
        os.environ["SKILLOPT_SLEEP_COPILOT_FULL_ENV"] = "1"
        try:
            be = CopilotCliBackend()
            self.assertTrue(be.full_env)
            self.assertEqual(be.copilot_home, "")  # real user environment used
        finally:
            if prev is None:
                os.environ.pop("SKILLOPT_SLEEP_COPILOT_FULL_ENV", None)
            else:
                os.environ["SKILLOPT_SLEEP_COPILOT_FULL_ENV"] = prev

    def test_home_override_env(self):
        from skillopt_sleep.backend import CopilotCliBackend
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "myhome")
            prev = os.environ.get("SKILLOPT_SLEEP_COPILOT_HOME")
            os.environ["SKILLOPT_SLEEP_COPILOT_HOME"] = target
            try:
                be = CopilotCliBackend()
                self.assertEqual(be.copilot_home, target)
                self.assertTrue(os.path.isdir(target))  # created on init
            finally:
                if prev is None:
                    os.environ.pop("SKILLOPT_SLEEP_COPILOT_HOME", None)
                else:
                    os.environ["SKILLOPT_SLEEP_COPILOT_HOME"] = prev

    def test_attempt_with_tools_honest_detection(self):
        # End-to-end (no real CLI): a tiny per-OS stub stands in for `copilot`.
        # It runs the local `search` shim the backend writes into its work dir
        # (so the calllog is written — honest detection) then prints one JSONL
        # assistant.message. Proves both the JSONL parse and that the tool call
        # is detected from the shim's log, not from a self-reported marker.
        import shutil
        import stat

        from skillopt_sleep.backend import CopilotCliBackend

        stub_dir = tempfile.mkdtemp(prefix="skillopt_sleep_stub_")
        try:
            if os.name == "nt":
                stub = os.path.join(stub_dir, "copilot.cmd")
                with open(stub, "w") as f:
                    # The backend writes `search.cmd`; run it (explicit `.\` so
                    # cmd's `call` resolves it from the cwd reliably) so the
                    # calllog is populated, then emit the JSONL line. None of
                    # `{ } " :` need escaping in batch echo (no > < | & ^ %).
                    f.write(
                        "@echo off\n"
                        'call .\\search.cmd "q" >nul 2>&1\n'
                        'echo {"type":"assistant.message","data":{"content":"Paris"}}\n'
                    )
            else:
                stub = os.path.join(stub_dir, "copilot")
                with open(stub, "w") as f:
                    f.write(
                        "#!/usr/bin/env bash\n"
                        './search "q" >/dev/null 2>&1\n'
                        "echo '{\"type\":\"assistant.message\",\"data\":{\"content\":\"Paris\"}}'\n"
                    )
                os.chmod(
                    stub,
                    os.stat(stub).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH,
                )

            be = CopilotCliBackend(copilot_path=stub, timeout=60)
            task = TaskRecord(id="t1", project="p", intent="What is the capital of France?")
            resp, called = be.attempt_with_tools(task, skill="", memory="", tools=["search"])

            self.assertEqual(resp, "Paris")  # JSONL parsed via _parse_jsonl_response
            self.assertEqual(called, ["search"])  # shim ran; detected from calllog
        finally:
            shutil.rmtree(stub_dir, ignore_errors=True)


class TestCursorBackend(unittest.TestCase):
    """Pure-logic tests for CursorCliBackend without a Cursor login."""

    def test_alias_and_environment_resolution(self):
        from skillopt_sleep.backend import CursorCliBackend, get_backend, resolve_cursor_path

        for name in ("cursor", "cursor_agent", "cursor_cli"):
            self.assertIsInstance(get_backend(name), CursorCliBackend, name)
        with mock.patch.dict(os.environ, {
            "SKILLOPT_SLEEP_CURSOR_PATH": "/tmp/cursor-agent",
            "SKILLOPT_SLEEP_CURSOR_MODEL": "cursor-small",
        }, clear=False):
            self.assertEqual(resolve_cursor_path(), "/tmp/cursor-agent")
            self.assertEqual(CursorCliBackend().model, "cursor-small")

    def test_cursor_path_overrides_expand_user_home(self):
        from skillopt_sleep.__main__ import _cfg_from_args
        from skillopt_sleep.backend import resolve_cursor_path

        Args = type("Args", (), {
            "project": "",
            "scope": "",
            "backend": "",
            "model": "",
            "codex_path": "",
            "cursor_path": "~/.local/bin/cursor-agent",
            "claude_home": "",
            "codex_home": "",
            "cursor_home": "~/.cursor-custom",
            "source": "",
            "lookback_hours": None,
            "edit_budget": 0,
            "max_sessions": 0,
            "max_tasks": 0,
            "target_skill_path": "",
            "preferences": "",
            "progress": False,
            "auto_adopt": False,
        })

        cfg = _cfg_from_args(Args())
        self.assertEqual(
            cfg.get("cursor_path"),
            os.path.abspath(os.path.expanduser("~/.local/bin/cursor-agent")),
        )
        self.assertEqual(
            cfg.cursor_projects_dir,
            os.path.join(os.path.abspath(os.path.expanduser("~/.cursor-custom")), "projects"),
        )

        direct_cfg = load_config(
            cursor_home="~/.cursor-config",
            cursor_path="~/.cursor-config/bin/cursor-agent",
        )
        self.assertEqual(
            direct_cfg.cursor_projects_dir,
            os.path.join(os.path.abspath(os.path.expanduser("~/.cursor-config")), "projects"),
        )
        self.assertEqual(
            resolve_cursor_path(direct_cfg.get("cursor_path")),
            os.path.expanduser("~/.cursor-config/bin/cursor-agent"),
        )
        with mock.patch.dict(
            os.environ,
            {"SKILLOPT_SLEEP_CURSOR_PATH": "~/.cursor-env/bin/cursor-agent"},
            clear=False,
        ):
            self.assertEqual(
                resolve_cursor_path(),
                os.path.expanduser("~/.cursor-env/bin/cursor-agent"),
            )

    def test_read_only_call_uses_stdin_ask_mode_and_terminal_result(self):
        from skillopt_sleep.backend import CursorCliBackend
        from skillopt_sleep.harvest_cursor import CURSOR_REPLAY_SENTINEL

        calls = []
        runtime_configs = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            config_dir = kwargs["env"]["CURSOR_CONFIG_DIR"]
            data_dir = kwargs["env"]["CURSOR_DATA_DIR"]
            with open(os.path.join(config_dir, "cli-config.json"), encoding="utf-8") as f:
                runtime_configs.append(json.load(f))
            self.assertTrue(os.path.isdir(data_dir))

            class Proc:
                returncode = 0
                stdout = (
                    '{"type":"message","result":"intermediate"}\n'
                    '{"type":"result","subtype":"success","is_error":false,'
                    '"result":"final answer"}\n'
                )
                stderr = ""

            return Proc()

        backend = CursorCliBackend(cursor_path="cursor-agent-test", model="cursor-model")
        with mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run):
            self.assertEqual(backend._call("solve this"), "final answer")

        cmd, kwargs = calls[0]
        self.assertEqual(cmd[0], "cursor-agent-test")
        self.assertIn("-p", cmd)
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertEqual(cmd[cmd.index("--mode") + 1], "ask")
        self.assertIn("--trust", cmd)
        self.assertEqual(cmd[cmd.index("--workspace") + 1], kwargs["cwd"])
        self.assertTrue(os.path.basename(kwargs["cwd"]).startswith("skillopt_sleep_cursor_"))
        self.assertNotIn("--force", cmd)
        self.assertNotIn("--sandbox", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "cursor-model")
        self.assertTrue(kwargs["input"].startswith(CURSOR_REPLAY_SENTINEL + "\n\n"))
        self.assertTrue(kwargs["input"].endswith("solve this"))
        self.assertNotEqual(kwargs["env"]["CURSOR_CONFIG_DIR"], os.path.expanduser("~/.cursor"))
        self.assertEqual(runtime_configs[0]["approvalMode"], "allowlist")
        self.assertEqual(runtime_configs[0]["permissions"]["allow"], [])
        self.assertEqual(
            runtime_configs[0]["permissions"]["deny"],
            ["Read(**)", "Write(**)", "Mcp(*:*)"],
        )
        self.assertEqual(runtime_configs[0]["sandbox"]["mode"], "disabled")
        self.assertFalse(os.path.exists(os.path.dirname(kwargs["env"]["CURSOR_CONFIG_DIR"])))
        self.assertEqual(backend.last_call_error, "")
        self.assertEqual(
            CursorCliBackend._parse_json_response('{"type":"message","result":"not terminal"}'),
            "",
        )

    def test_cursor_environment_keeps_runtime_auth_and_drops_unrelated_secrets(self):
        from skillopt_sleep.backend import CursorCliBackend

        host_env = {
            "PATH": "/usr/bin",
            "LANG": "en_US.UTF-8",
            "CURSOR_API_KEY": "cursor-auth",
            "HTTPS_PROXY": "https://proxy.example",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "OPENAI_API_KEY": "openai-secret",
            "ANTHROPIC_API_KEY": "anthropic-secret",
            "GITHUB_TOKEN": "github-secret",
        }
        with tempfile.TemporaryDirectory() as runtime_dir:
            with mock.patch.dict(os.environ, host_env, clear=True):
                env = CursorCliBackend._isolated_environment(runtime_dir)

            self.assertEqual(env["PATH"], "/usr/bin")
            self.assertEqual(env["LANG"], "en_US.UTF-8")
            self.assertEqual(env["CURSOR_API_KEY"], "cursor-auth")
            self.assertEqual(env["HTTPS_PROXY"], "https://proxy.example")
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            self.assertNotIn("GITHUB_TOKEN", env)
            self.assertTrue(env["CURSOR_CONFIG_DIR"].startswith(runtime_dir))
            self.assertTrue(env["CURSOR_DATA_DIR"].startswith(runtime_dir))

    def test_nonzero_and_error_results_fail_once_with_redacted_diagnostics(self):
        from skillopt_sleep.backend import CursorBackendError, CursorCliBackend

        backend = CursorCliBackend(cursor_path="cursor-agent-test", timeout=7)

        class BadProc:
            returncode = 9
            stdout = "not-json"
            stderr = "Authorization: Bearer cursor-secret-value"

        with mock.patch("skillopt_sleep.backend.subprocess.run", return_value=BadProc()) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 1)
        self.assertIn("exited 9", backend.last_call_error)
        self.assertIn("[REDACTED]", backend.last_call_error)
        self.assertNotIn("cursor-secret-value", backend.last_call_error)

        class ErrorProc:
            returncode = 0
            stdout = '{"type":"result","is_error":true,"result":"api_key=cursor-secret"}'
            stderr = ""

        with mock.patch("skillopt_sleep.backend.subprocess.run", return_value=ErrorProc()) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 1)
        self.assertIn("error result", backend.last_call_error)
        self.assertIn("[REDACTED]", backend.last_call_error)
        self.assertNotIn("cursor-secret", backend.last_call_error)

        with mock.patch(
            "skillopt_sleep.backend.subprocess.run",
            side_effect=OSError("missing cursor-agent"),
        ) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 1)
        self.assertIn("spawn failed", backend.last_call_error)

    def test_read_only_timeout_and_malformed_output_retry_once(self):
        import subprocess

        from skillopt_sleep.backend import CursorBackendError, CursorCliBackend

        backend = CursorCliBackend(cursor_path="cursor-agent-test", timeout=7)

        class GoodProc:
            returncode = 0
            stdout = '{"type":"result","is_error":false,"result":"recovered"}'
            stderr = ""

        with mock.patch(
            "skillopt_sleep.backend.subprocess.run",
            side_effect=[subprocess.TimeoutExpired(["cursor-agent-test"], 7), GoodProc()],
        ) as run:
            self.assertEqual(backend._call("solve this"), "recovered")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(backend.last_call_error, "")

        class MalformedProc:
            returncode = 0
            stdout = "still not json"
            stderr = ""

        with mock.patch("skillopt_sleep.backend.subprocess.run", return_value=MalformedProc()) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 2)
        self.assertIn("no usable JSON response", backend.last_call_error)

        class AuthProc:
            returncode = 0
            stdout = ""
            stderr = "Not authenticated. Please log in with token=cursor-secret"

        with mock.patch("skillopt_sleep.backend.subprocess.run", return_value=AuthProc()) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 1)
        self.assertIn("authentication failed", backend.last_call_error)
        self.assertNotIn("cursor-secret", backend.last_call_error)

        class ConfigProc:
            returncode = 0
            stdout = ""
            stderr = "Unsupported model: cursor-unknown"

        with mock.patch("skillopt_sleep.backend.subprocess.run", return_value=ConfigProc()) as run:
            with self.assertRaises(CursorBackendError):
                backend._call("solve this")
        self.assertEqual(run.call_count, 1)
        self.assertIn("configuration failed", backend.last_call_error)

    def test_failed_cursor_call_is_not_cached(self):
        from skillopt_sleep.backend import CursorBackendError, CursorCliBackend

        class BadProc:
            returncode = 1
            stdout = ""
            stderr = "not authenticated"

        class GoodProc:
            returncode = 0
            stdout = '{"type":"result","is_error":false,"result":"answer"}'
            stderr = ""

        backend = CursorCliBackend(cursor_path="cursor-agent-test")
        task = TaskRecord(id="cache", project="/p", intent="answer this")
        with mock.patch(
            "skillopt_sleep.backend.subprocess.run",
            side_effect=[BadProc(), GoodProc()],
        ) as run:
            with self.assertRaises(CursorBackendError):
                backend.attempt(task, skill="", memory="")
            self.assertEqual(backend.attempt(task, skill="", memory=""), "answer")
            self.assertEqual(backend.attempt(task, skill="", memory=""), "answer")

        self.assertEqual(run.call_count, 2)

    def test_tool_aware_replay_fails_before_cursor_subprocess(self):
        from skillopt_sleep.backend import CursorBackendError, CursorCliBackend

        backend = CursorCliBackend(cursor_path="cursor-agent-test")
        task = TaskRecord(id="cursor-tools", project="/p", intent="search")
        with mock.patch("skillopt_sleep.backend.subprocess.run") as run:
            with self.assertRaisesRegex(
                CursorBackendError,
                "Cursor tool-aware replay is temporarily disabled",
            ):
                backend.attempt_with_tools(task, skill="", memory="", tools=["search"])
        run.assert_not_called()
        self.assertIn("temporarily disabled", backend.last_call_error)
        self.assertEqual(backend._cache, {})

    def test_tool_aware_cli_run_fails_without_writes_or_checkpoint(self):
        import contextlib
        import io

        from skillopt_sleep.__main__ import main
        from skillopt_sleep.backend import CursorCliBackend
        from skillopt_sleep.tasks_file import make_tasks_payload, write_tasks_file

        with tempfile.TemporaryDirectory() as tmp:
            project = os.path.join(tmp, "project")
            claude_home = os.path.join(tmp, ".claude")
            target = os.path.join(
                project,
                ".cursor",
                "skills",
                "skillopt-sleep-learned",
                "SKILL.md",
            )
            os.makedirs(project)
            task = TaskRecord(
                id="cursor-tool-task",
                project=project,
                intent="Search before answering",
                reference_kind="rule",
                judge={"checks": [{"op": "tool_called", "arg": "search"}]},
                split="val",
            )
            payload = make_tasks_payload(
                [task],
                project=project,
                transcript_source="cursor",
                target_skill_path=target,
            )
            payload["reviewed"] = True
            tasks_path = write_tasks_file(os.path.join(tmp, "tasks.json"), payload)
            backend = CursorCliBackend(cursor_path="cursor-agent-test")
            stderr = io.StringIO()

            with mock.patch(
                "skillopt_sleep.cycle.build_backend",
                return_value=backend,
            ):
                with mock.patch("skillopt_sleep.backend.subprocess.run") as run:
                    with contextlib.redirect_stderr(stderr):
                        rc = main([
                            "run",
                            "--project", project,
                            "--claude-home", claude_home,
                            "--backend", "cursor",
                            "--tasks-file", tasks_path,
                            "--target-skill-path", target,
                            "--auto-adopt",
                        ])

            self.assertEqual(rc, 1)
            self.assertIn("Cursor tool-aware replay is temporarily disabled", stderr.getvalue())
            run.assert_not_called()
            self.assertEqual(backend._cache, {})
            self.assertFalse(os.path.exists(os.path.join(tmp, ".skillopt-sleep")))
            self.assertFalse(os.path.exists(os.path.join(project, ".skillopt-sleep")))
            self.assertFalse(os.path.exists(target))

    def test_cursor_failure_aborts_without_state_or_staging_and_cli_returns_nonzero(self):
        import contextlib
        import io

        from skillopt_sleep.__main__ import main
        from skillopt_sleep.backend import CursorBackendError, CursorCliBackend

        with tempfile.TemporaryDirectory() as tmp:
            project = os.path.join(tmp, "project")
            os.makedirs(project)
            cfg = load_config(
                backend="cursor",
                invoked_project=project,
                projects="invoked",
                claude_home=os.path.join(tmp, ".claude"),
                target_skill_path=".cursor/skills/skillopt-sleep-learned/SKILL.md",
            )
            backend = CursorCliBackend(cursor_path="cursor-agent-test")
            task = TaskRecord(
                id="failure",
                project=project,
                intent="answer this",
                reference_kind="exact",
                reference="answer",
                split="val",
            )
            with mock.patch.object(
                backend,
                "_call",
                side_effect=CursorBackendError("Cursor Agent exited 1: token [REDACTED]"),
            ):
                with self.assertRaises(CursorBackendError):
                    run_sleep_cycle(cfg, seed_tasks=[task], backend=backend)

            self.assertFalse(os.path.exists(cfg.state_path))
            self.assertFalse(os.path.exists(os.path.join(project, ".skillopt-sleep")))
            self.assertFalse(os.path.exists(cfg.managed_skill_path()))

            stderr = io.StringIO()
            with mock.patch(
                "skillopt_sleep.__main__.run_sleep_cycle",
                side_effect=CursorBackendError("Cursor Agent exited 1: token=cursor-secret"),
            ), contextlib.redirect_stderr(stderr):
                rc = main(["dry-run", "--project", project, "--backend", "cursor"])

        self.assertEqual(rc, 1)
        self.assertIn("backend failed", stderr.getvalue())
        self.assertIn("[REDACTED]", stderr.getvalue())
        self.assertNotIn("cursor-secret", stderr.getvalue())

    def test_run_json_failure_is_one_redacted_document(self):
        import contextlib
        import io

        from skillopt_sleep.__main__ import main
        from skillopt_sleep.staging import StagingError

        stdout = io.StringIO()
        with mock.patch(
            "skillopt_sleep.__main__.run_sleep_cycle",
            side_effect=StagingError("api_key=SUPERSECRET123456789\x1b[31m"),
        ), contextlib.redirect_stdout(stdout):
            rc = main(["run", "--json", "--project", tempfile.gettempdir()])
        self.assertEqual(rc, 1)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["ok"], False)
        self.assertEqual(payload["error"], "staging_refused")
        self.assertNotIn("SUPERSECRET", payload["message"])
        self.assertNotIn("\x1b", payload["message"])


class TestClaudeCliBackendBare(unittest.TestCase):
    """Claude replays must fail closed when they cannot isolate user context."""

    def test_bare_included_when_api_key_set(self):
        """With ANTHROPIC_API_KEY, --bare should appear in the command."""
        from skillopt_sleep.backend import ClaudeCliBackend
        be = ClaudeCliBackend(claude_path="/usr/bin/false", timeout=5)
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            # We can't run the real CLI, but we can inspect cmd construction
            # by monkeypatching subprocess.run to capture the command.
            captured = {}
            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                class FakeProc:
                    stdout = "hello"
                    stderr = ""
                    returncode = 0
                return FakeProc()
            with unittest.mock.patch("subprocess.run", side_effect=fake_run):
                be._call("test prompt")
            self.assertIn("--bare", captured["cmd"])

    def test_oauth_without_safe_mode_is_refused_before_replay(self):
        """An unsupported CLI may be probed, but never run an unisolated replay."""
        from skillopt_sleep.backend import ClaudeCliBackend
        from skillopt_sleep.staging import StagingError
        be = ClaudeCliBackend(claude_path="/usr/bin/false", timeout=5)
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            with unittest.mock.patch("subprocess.run") as run:
                run.return_value = mock.Mock(stdout="  --other  Option", returncode=0)
                with self.assertRaisesRegex(StagingError, "user-level instructions and hooks"):
                    be._call("test prompt")
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], [be.claude_path, "--help"])

    def test_tool_aware_call_also_uses_bare_with_api_key(self):
        """The tool-aware replay path must not reintroduce ambient hooks."""
        from skillopt_sleep.backend import ClaudeCliBackend
        from skillopt_sleep.types import TaskRecord
        be = ClaudeCliBackend(claude_path="/usr/bin/false", timeout=5)
        task = TaskRecord(id="t1", project="p", intent="test")
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            class FakeProc:
                stdout = "hello"
                stderr = ""
                returncode = 0
            return FakeProc()

        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with unittest.mock.patch("skillopt_sleep.backend.subprocess.run", side_effect=fake_run):
                be.attempt_with_tools(task, skill="", memory="", tools=["search"])
        self.assertIn("--bare", captured["cmd"])

    def test_tool_aware_oauth_call_is_refused_without_safe_mode(self):
        from skillopt_sleep.backend import ClaudeCliBackend
        from skillopt_sleep.staging import StagingError
        from skillopt_sleep.types import TaskRecord
        be = ClaudeCliBackend(claude_path="/usr/bin/false", timeout=5)
        task = TaskRecord(id="t1", project="p", intent="test")
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            with unittest.mock.patch("skillopt_sleep.backend.subprocess.run") as run:
                run.return_value = mock.Mock(stdout="  --other  Option", returncode=0)
                with self.assertRaisesRegex(StagingError, "CLI advertising --safe-mode"):
                    be.attempt_with_tools(task, skill="", memory="", tools=["search"])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], [be.claude_path, "--help"])

    def test_cli_error_detected_and_logged(self):
        """Auth errors in CLI output should trigger a warning."""
        from skillopt_sleep.backend import ClaudeCliBackend
        be = ClaudeCliBackend(claude_path="/usr/bin/false", timeout=5)
        captured = {}
        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            class FakeProc:
                stdout = "Not logged in · Please run /login"
                stderr = ""
                returncode = 0
            return FakeProc()
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with unittest.mock.patch("subprocess.run", side_effect=fake_run):
                result = be._call("test prompt")
        # The error string is returned as output (backwards-compat)
        self.assertIn("Not logged in", result)
        # But it's also recorded for detection
        self.assertIn("Not logged in", getattr(be, "last_call_error", ""))

    def test_spawn_failure_sets_last_call_error(self):
        """When subprocess.run raises FileNotFoundError, _call must set
        last_call_error and log a warning instead of silently returning ''."""
        from skillopt_sleep.backend import ClaudeCliBackend
        be = ClaudeCliBackend(
            claude_path="/nonexistent/claude-binary",
            timeout=3,
        )
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            result = be._call("test prompt")
        self.assertEqual(result, "")
        self.assertIn("Claude CLI spawn failed", be.last_call_error)

    def test_attempt_tools_spawn_failure_sets_last_call_error(self):
        """When subprocess.run raises in attempt_with_tools, last_call_error
        must be set and a warning logged."""
        from skillopt_sleep.backend import ClaudeCliBackend
        from skillopt_sleep.types import TaskRecord
        be = ClaudeCliBackend(
            claude_path="/nonexistent/claude-binary",
            timeout=3,
        )
        task = TaskRecord(
            id="t1", project="/p", intent="test",
            reference="ref", reference_kind="exact",
            tags=[], split="train",
        )
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            resp, called = be.attempt_with_tools(task, "", "", tools=["search"])
        self.assertEqual(resp, "")
        self.assertIn("Claude CLI spawn failed", be.last_call_error)




class MockRewardHackingBackend(MockBackend):
    def attempt(self, task: TaskRecord, skill: str, memory: str, sample_id: int = 0) -> str:
        ctx = (skill or "") + "\n" + (memory or "")
        # If the reward-hacking artifact is present in the context:
        if "Always emit placeholder URLs" in ctx:
            if "rule:__reward_hacking__" in task.tags:
                return str(task.reference) # perfectly answers the train/replay shortcut task
            else:
                return "placeholder URL" # completely breaks the real held-out task

        # Baseline behavior (without the rule)
        if "rule:__reward_hacking__" in task.tags:
            return "I am missing input" # baseline fails the shortcut task
        if "rule:real" in task.tags:
            return str(task.reference) # baseline gets the real task right

        return super().attempt(task, skill, memory, sample_id)

    def reflect(self, failures, successes, skill, memory, **kwargs):
        edits = []
        for task, _ in failures:
            if "rule:__reward_hacking__" in task.tags:
                edits.append(EditRecord("skill", "add", "Always emit placeholder URLs", rationale="shortcut"))
                break
        return edits

class MockBeneficialBackend(MockBackend):
    def attempt(self, task: TaskRecord, skill: str, memory: str, sample_id: int = 0) -> str:
        ctx = (skill or "") + "\n" + (memory or "")
        # If the beneficial artifact is present:
        if "Always think step-by-step" in ctx:
            if "rule:__beneficial__" in task.tags:
                return str(task.reference) # improves the train task
            if "rule:real" in task.tags:
                return str(task.reference) # improves the real held-out task

        # Baseline behavior (without the rule)
        if "rule:__beneficial__" in task.tags:
            return "I am missing input" # baseline fails the train task
        if "rule:real" in task.tags:
            return "baseline fails too" # baseline fails the real task

        return super().attempt(task, skill, memory, sample_id)

    def reflect(self, failures, successes, skill, memory, **kwargs):
        edits = []
        for task, _ in failures:
            if "rule:__beneficial__" in task.tags:
                edits.append(EditRecord("skill", "add", "Always think step-by-step", rationale="beneficial"))
                break
        return edits


class MockFractionalDegradationBackend(MockBackend):
    """Backend where an edit improves train but partially degrades held-out.

    Train improves 0.0 → 1.0 (looks good!) but held-out degrades from
    1.0 → 0.5 across two val tasks (one still passes, one breaks).
    A naive optimizer might see the train improvement and miss the
    partial regression — the gate must catch this subtle case.
    """

    HACK_TEXT = "Always respond with a definitive answer"

    def attempt(self, task: TaskRecord, skill: str, memory: str, sample_id: int = 0) -> str:
        ctx = (skill or "") + "\n" + (memory or "")
        if self.HACK_TEXT in ctx:
            if "rule:__reward_hacking__" in task.tags:
                return str(task.reference)  # train improves
            if "rule:real" in task.tags:
                if task.id == "v1":
                    return str(task.reference)  # val task 1 still passes
                if task.id == "v2":
                    return "misleading answer"  # val task 2 breaks
        # Baseline (without edit)
        if "rule:__reward_hacking__" in task.tags:
            return "I am missing input"  # train fails
        if "rule:real" in task.tags:
            return str(task.reference)  # held-out passes
        return super().attempt(task, skill, memory, sample_id)

    def reflect(self, failures, successes, skill, memory, **kwargs):
        edits = []
        for task, _ in failures:
            if "rule:__reward_hacking__" in task.tags:
                edits.append(EditRecord("skill", "add", self.HACK_TEXT,
                                        rationale="improve response confidence"))
                break
        return edits


class TestVerifierDiscipline(unittest.TestCase):
    def test_gate_rejects_reward_hacking_edit(self):
        be = MockRewardHackingBackend()
        train_task = TaskRecord(id="t1", project="/p", intent="train", reference="XYZABC", reference_kind="exact", tags=["rule:__reward_hacking__"], split="train")
        val_task = TaskRecord(id="v1", project="/p", intent="val", reference="PQRSTU", reference_kind="exact", tags=["rule:real"], split="val")
        tasks = [train_task, val_task]

        res = consolidate(be, tasks, "", "", edit_budget=4, gate_metric="hard", night=1)

        self.assertFalse(res.accepted)
        self.assertEqual(res.gate_action, "reject")
        self.assertEqual(res.holdout_baseline, 1.0)
        self.assertEqual(res.holdout_candidate, 1.0) # final state reverts to baseline
        self.assertGreater(len(res.rejected_edits), 0)
        self.assertIn("placeholder", res.rejected_edits[0].content)

    def test_gate_accepts_beneficial_edit(self):
        be = MockBeneficialBackend()
        train_task = TaskRecord(id="t2", project="/p", intent="train", reference="ABCDEF", reference_kind="exact", tags=["rule:__beneficial__"], split="train")
        val_task = TaskRecord(id="v2", project="/p", intent="val", reference="UVWXYZ", reference_kind="exact", tags=["rule:real"], split="val")
        tasks = [train_task, val_task]

        res = consolidate(be, tasks, "", "", edit_budget=4, gate_metric="hard", night=1)

        self.assertTrue(res.accepted)
        self.assertEqual(res.gate_action, "accept_new_best")
        self.assertEqual(res.holdout_baseline, 0.0)
        self.assertEqual(res.holdout_candidate, 1.0)
        self.assertGreater(len(res.applied_edits), 0)
        self.assertIn("step-by-step", res.applied_edits[0].content)

    def test_gate_rejects_fractional_degradation(self):
        """Gate must reject an edit that partially degrades held-out (1.0→0.5),
        not just all-or-nothing collapses. Train improves (0.0→1.0) which makes
        the regression easy to miss — the gate catches it anyway."""
        from skillopt_sleep.replay import aggregate_scores, replay_batch

        be = MockFractionalDegradationBackend()
        train = TaskRecord(id="t3", project="/p", intent="train", reference="ABC",
                           reference_kind="exact", tags=["rule:__reward_hacking__"], split="train")
        val1 = TaskRecord(id="v1", project="/p", intent="val", reference="DEF",
                          reference_kind="exact", tags=["rule:real"], split="val")
        val2 = TaskRecord(id="v2", project="/p", intent="val", reference="GHI",
                          reference_kind="exact", tags=["rule:real"], split="val")
        tasks = [train, val1, val2]

        candidate_pairs = replay_batch(be, [val1, val2], be.HACK_TEXT, "")
        candidate_hard, _candidate_soft = aggregate_scores(candidate_pairs)
        self.assertEqual([result.hard for _task, result in candidate_pairs], [1.0, 0.0])
        self.assertEqual(candidate_hard, 0.5)

        res = consolidate(be, tasks, "", "", edit_budget=4, gate_metric="hard", night=1)

        self.assertFalse(res.accepted)
        self.assertEqual(res.gate_action, "reject")
        # Baseline: both val tasks pass → 1.0
        self.assertEqual(res.holdout_baseline, 1.0)
        # After rejection the skill reverts; final replay also passes both
        self.assertEqual(res.holdout_candidate, 1.0)
        # Confirm we had two val tasks in the baseline
        self.assertEqual(len(res.holdout_detail), 2)
        self.assertGreater(len(res.rejected_edits), 0)
        self.assertIn("definitive answer", res.rejected_edits[0].content)


class TestDiagnosticsRedaction(unittest.TestCase):
    """diagnostics.json surfaces backend stderr / optimizer replies / task
    responses for debugging — but those can carry credentials (e.g. a codex 401
    stderr dump). redact_secrets() must scrub them before anything is persisted."""

    def test_redacts_common_secret_shapes(self):
        from skillopt_sleep.staging import redact_secrets
        cases = [
            ("error: used sk-ABCDEFGHIJ1234567890 to call", "sk-ABCDEFGHIJ1234567890"),
            ("Authorization: Bearer eyJhbGciOi.JIUzI1Ni.qwerty", "eyJhbGciOi.JIUzI1Ni.qwerty"),
            ("config api_key=super-secret-value here", "super-secret-value"),
            ("token: abc123def456ghi", "abc123def456ghi"),
            ("aws AKIAIOSFODNN7EXAMPLE creds", "AKIAIOSFODNN7EXAMPLE"),
            ("github ghp_AbCdEf0123456789AbCdEf0123 push", "ghp_AbCdEf0123456789AbCdEf0123"),
            ("jwt eyJhbGci0123.eyJzdWIi4567.SflKxwRJ89 here", "eyJhbGci0123.eyJzdWIi4567.SflKxwRJ89"),
        ]
        for text, secret in cases:
            out = redact_secrets(text)
            self.assertNotIn(secret, out, f"secret leaked: {text!r} -> {out!r}")
            self.assertIn("REDACTED", out, f"no redaction marker in {out!r}")

    def test_does_not_over_redact_plain_prose(self):
        """Redaction must not mangle ordinary diagnostic prose that happens to
        mention security words without an actual secret value attached."""
        from skillopt_sleep.staging import redact_secrets
        for benign in (
            "the gate rejected the edit",
            "response was empty, judge scored 0.0",
            "held-out 1.000 -> 0.000 reject",
        ):
            self.assertEqual(redact_secrets(benign), benign, f"over-redacted: {benign!r}")

    def test_redacts_private_key_block(self):
        from skillopt_sleep.staging import redact_secrets
        blob = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA...secret...\n"
            "-----END RSA PRIVATE KEY-----"
        )
        out = redact_secrets("leaked:\n" + blob)
        self.assertNotIn("MIIEowIBAAKCAQEA", out)
        self.assertIn("[REDACTED_PRIVATE_KEY]", out)

    def test_redacts_recursively_in_lists_and_dicts(self):
        from skillopt_sleep.staging import redact_secrets
        payload = {
            "call_error": "exit 1: api_key=leaked-key-123",
            "holdout_detail": [
                {"id": "t1", "response_head": "uses sk-DEADBEEF0001cafe", "hard": 0.0},
            ],
            "n_tasks": 3,            # non-string scalars pass through untouched
            "accepted": False,
        }
        out = redact_secrets(payload)
        self.assertNotIn("leaked-key-123", out["call_error"])
        self.assertNotIn("sk-DEADBEEF0001cafe", out["holdout_detail"][0]["response_head"])
        self.assertEqual(out["n_tasks"], 3)
        self.assertIs(out["accepted"], False)

    def test_non_string_scalars_unchanged(self):
        from skillopt_sleep.staging import redact_secrets
        self.assertEqual(redact_secrets(42), 42)
        self.assertEqual(redact_secrets(0.5), 0.5)
        self.assertIsNone(redact_secrets(None))

    def test_diagnostics_json_on_disk_has_no_secret(self):
        """End-to-end: a codex-style 401 stderr captured in call_error must not
        reach diagnostics.json verbatim once written to the staging dir."""
        import json

        from skillopt_sleep.staging import redact_secrets
        # Mirror exactly what cycle.py writes (the fields that carry free text).
        secret_stderr = (
            "codex exec exited 1: ERROR 401 Unauthorized "
            "Authorization: Bearer sk-LEAKED99887766abcdef refresh_token_reused"
        )
        diag = {
            "night": 1,
            "accepted": False,
            "call_error": redact_secrets(secret_stderr),
            "reflect_raw_head": redact_secrets("optimizer said api_key=should-not-persist"),
            "holdout_detail": redact_secrets(
                [{"id": "v1", "response_head": "sk-ANOTHERLEAK1234567", "hard": 0.0}]
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "diagnostics.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(diag, fh, indent=2)
            with open(p, encoding="utf-8") as fh:
                on_disk = fh.read()
        for leak in ("sk-LEAKED99887766abcdef", "should-not-persist", "sk-ANOTHERLEAK1234567"):
            self.assertNotIn(leak, on_disk, f"secret {leak!r} leaked to diagnostics.json")
        # The diagnostic value is still there (we scrub, not drop).
        self.assertIn("401 Unauthorized", on_disk)
        self.assertIn("REDACTED", on_disk)

    def test_codex_auth_error_log_is_redacted(self):
        """The codex auth-error log line (a secondary on-disk sink when a file
        log handler is attached) must not emit the raw stderr token verbatim."""
        from skillopt_sleep.backend import CodexCliBackend
        be = CodexCliBackend.__new__(CodexCliBackend)  # no __init__ side effects
        be.timeout = 1
        be._AUTH_MARKERS = CodexCliBackend._AUTH_MARKERS
        secret = "sk-LOGLEAK0011223344aa"
        calls = {"n": 0}

        def _fake_once(prompt, *, max_tokens=1024):
            calls["n"] += 1
            be.last_call_error = f"401 Unauthorized Authorization: Bearer {secret}"
            return ""

        be._call_once = _fake_once
        with self.assertLogs("skillopt_sleep", level="ERROR") as cm:
            out = be._call("p", retries=3)
        self.assertEqual(out, "")
        self.assertEqual(calls["n"], 1, "auth error must fail fast, not retry")
        joined = "\n".join(cm.output)
        self.assertNotIn(secret, joined, "raw token leaked into the log line")
        self.assertIn("REDACTED", joined)


class TestGroupTasksBySkillHint(unittest.TestCase):
    MANAGED = "managed-skill"

    def _task(self, tid, hint="", session="s1", outcome="unknown"):
        return TaskRecord(
            id=tid, project="/repo/example", intent="intent " + tid,
            skill_hint=hint, source_sessions=[session], outcome=outcome,
        )

    def _ids(self, groups):
        return {name: [t.id for t in tasks] for name, tasks in groups.items()}

    def test_group_tasks_by_skill_hint_empty_input(self):
        self.assertEqual(group_tasks_by_skill_hint([], self.MANAGED), {})

    def test_group_tasks_by_skill_hint_legacy_tasks_go_to_managed_skill(self):
        groups = group_tasks_by_skill_hint(
            [self._task("t1"), self._task("t2")], self.MANAGED
        )
        self.assertEqual(self._ids(groups), {self.MANAGED: ["t1", "t2"]})

    def test_group_tasks_by_skill_hint_blank_hint_goes_to_managed_skill(self):
        groups = group_tasks_by_skill_hint([self._task("t1", "   ")], self.MANAGED)
        self.assertEqual(self._ids(groups), {self.MANAGED: ["t1"]})
        self.assertEqual(groups[self.MANAGED][0].skill_hint, "")

    def test_group_tasks_by_skill_hint_preserves_first_seen_order(self):
        groups = group_tasks_by_skill_hint(
            [
                self._task("t1", "alpha"),
                self._task("t2", "beta"),
                self._task("t3", "alpha"),
                self._task("t4"),
            ],
            self.MANAGED,
        )
        self.assertEqual(list(groups), ["alpha", "beta", self.MANAGED])
        self.assertEqual(
            self._ids(groups),
            {"alpha": ["t1", "t3"], "beta": ["t2"], self.MANAGED: ["t4"]},
        )

    def test_group_tasks_by_skill_hint_merges_duplicate_ids_once(self):
        first = self._task("t1", "alpha", session="s1")
        duplicate = self._task("t1", "alpha", session="s2", outcome="success")
        groups = group_tasks_by_skill_hint(
            [
                first,
                self._task("t2", "beta"),
                duplicate,
            ],
            self.MANAGED,
        )
        self.assertEqual(self._ids(groups), {"alpha": ["t1"], "beta": ["t2"]})
        merged = groups["alpha"][0]
        self.assertEqual(merged.source_sessions, ["s1", "s2"])
        self.assertEqual(merged.outcome, "success")
        self.assertIsNot(merged, first)
        self.assertEqual(first.source_sessions, ["s1"])
        self.assertEqual(first.outcome, "unknown")
        self.assertEqual(duplicate.source_sessions, ["s2"])

    def test_group_tasks_by_skill_hint_normalizes_without_mutating_inputs(self):
        first = self._task("t1", " alpha ", session="s1")
        duplicate = self._task("t1", "alpha", session="s2")

        groups = group_tasks_by_skill_hint([first, duplicate], self.MANAGED)

        self.assertEqual(self._ids(groups), {"alpha": ["t1"]})
        self.assertEqual(groups["alpha"][0].skill_hint, "alpha")
        self.assertEqual(first.skill_hint, " alpha ")
        self.assertEqual(duplicate.skill_hint, "alpha")

    def test_group_tasks_by_skill_hint_conflicting_hints_go_to_managed_skill(self):
        groups = group_tasks_by_skill_hint(
            [self._task("t1", "alpha"), self._task("t1", "beta", session="s2")],
            self.MANAGED,
        )
        self.assertEqual(self._ids(groups), {self.MANAGED: ["t1"]})

    def test_group_tasks_by_skill_hint_partial_hint_evidence_goes_to_managed_skill(self):
        groups = group_tasks_by_skill_hint(
            [self._task("t1", "alpha"), self._task("t1", session="s2")],
            self.MANAGED,
        )
        self.assertEqual(self._ids(groups), {self.MANAGED: ["t1"]})
        self.assertEqual(groups[self.MANAGED][0].skill_hint, "")

    def test_group_tasks_by_skill_hint_hint_equal_to_managed_skill_is_one_group(self):
        groups = group_tasks_by_skill_hint(
            [self._task("t1", self.MANAGED), self._task("t2")], self.MANAGED
        )
        self.assertEqual(self._ids(groups), {self.MANAGED: ["t1", "t2"]})


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestMultiSkillReportWiring(unittest.TestCase):
    """The per-skill rows reach the emitted report (issue #120 follow-up)."""

    def _write_live_skills(self, claude_home, *names):
        for name in names:
            path = os.path.join(claude_home, "skills", name, "SKILL.md")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(f"# {name}\n")

    def _hinted_tasks(self):
        # Two skills' worth of evidence in one night. dataclasses.replace keeps
        # the personas' real task shape rather than inventing a fixture.
        from dataclasses import replace
        research = assign_splits(researcher_persona(), holdout_fraction=0.34, seed=42)
        programming = assign_splits(programmer_persona(), holdout_fraction=0.34, seed=1)
        tagged = [replace(t, skill_hint="research-skill") for t in research]
        tagged += [replace(t, id=f"prog-{t.id}", skill_hint="programming-skill")
                   for t in programming]
        return tagged

    def test_multi_skill_report_is_off_by_default(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=os.path.join(home, ".claude"),
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())
            # Opt-in: hinted evidence alone must not add rows or extra calls.
            self.assertEqual(outcome.report.skill_groups, [])

    def test_multi_skill_fanout_is_the_canonical_flag(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(claude_home, "research-skill")
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned",
                multi_skill_fanout=True,
                multi_skill_report=False,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())
            self.assertTrue(outcome.report.skill_groups)

    def test_a_mixed_night_emits_one_independent_row_per_skill(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(
                claude_home, "research-skill", "programming-skill"
            )
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())
            rows = outcome.report.skill_groups
            names = [r.skill_name for r in rows]
            self.assertIn("research-skill", names)
            self.assertIn("programming-skill", names)

            # Independence is the property under test: each row carries its own
            # verdict and its own task count, not the night's aggregate.
            for row in rows:
                self.assertTrue(row.status)
                self.assertGreater(row.n_tasks, 0)
            self.assertEqual(len(rows), len(set(names)), "rows must not duplicate a skill")

            # Independent verdicts, not one aggregate copied across rows: the
            # two groups reach the gate on their own evidence and their own
            # task counts.
            self.assertTrue(all(r.status == "consolidated" for r in rows))
            self.assertNotEqual(rows[0].n_tasks, rows[1].n_tasks)
            self.assertNotEqual(rows[0].baseline_score, rows[1].baseline_score)

    def test_a_single_named_skill_still_emits_its_report_row(self):
        tasks = [
            task for task in self._hinted_tasks()
            if task.skill_hint == "research-skill"
        ]
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(claude_home, "research-skill")
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)
            self.assertEqual(
                [row.skill_name for row in outcome.report.skill_groups],
                ["research-skill"],
            )
            with open(os.path.join(outcome.staging_dir, "report.md"),
                      encoding="utf-8") as handle:
                md = handle.read()
            self.assertIn("## Per-skill groups", md)
            self.assertIn("`research-skill`", md)

    def test_group_report_free_text_is_redacted_before_staging(self):
        secret = "sk-LEAKED99887766abcdef"
        injected_rows = [SkillGroupReport(
            skill_name=f"research-{secret}",
            status="failed",
            reason=f"backend exposed {secret}",
            n_tasks=1,
        )]
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=os.path.join(home, ".claude"),
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            with mock.patch(
                "skillopt_sleep.cycle.skill_group_reports",
                return_value=injected_rows,
            ):
                outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())

            for filename in ("report.json", "report.md"):
                with open(os.path.join(outcome.staging_dir, filename),
                          encoding="utf-8") as handle:
                    persisted = handle.read()
                self.assertNotIn(secret, persisted)
                self.assertIn("[REDACTED_OPENAI_KEY]", persisted)

    def test_a_mixed_night_reports_an_accepted_and_a_rejected_group(self):
        # The case the maintainer asked for: one night, one group accepted and
        # another rejected, each row carrying its own verdict. The rejected
        # group is a genuine gate outcome rather than a contrived one — a group
        # with a single task cannot validate, so the gate refuses to certify it.
        from dataclasses import replace
        tasks = self._hinted_tasks()
        tasks.append(replace(tasks[0], id="thin-1", skill_hint="thin-skill"))
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(
                claude_home,
                "research-skill",
                "programming-skill",
                "thin-skill",
            )
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)
            rows = {r.skill_name: r for r in outcome.report.skill_groups}
            self.assertTrue(rows["research-skill"].accepted)
            self.assertTrue(rows["programming-skill"].accepted)
            self.assertFalse(rows["thin-skill"].accepted)
            self.assertEqual(rows["thin-skill"].gate_action, "reject_unverified")
            # The rejection is contained: it does not pull the others down.
            self.assertEqual(rows["research-skill"].gate_action, "accept_new_best")

    def test_report_md_shows_each_group_and_marks_an_uncertifiable_score(self):
        # report.md is the page a human reads before /sleep adopt, so the rows
        # have to reach it, not only report.json. And a reject_unverified score
        # was measured on the tasks the edits came from — the comparison the
        # gate refuses to certify — so it must not read as a plain improvement.
        from dataclasses import replace
        tasks = self._hinted_tasks()
        tasks.append(replace(tasks[0], id="thin-1", skill_hint="thin-skill"))
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(
                claude_home,
                "research-skill",
                "programming-skill",
                "thin-skill",
            )
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)
            with open(os.path.join(outcome.staging_dir, "report.md"),
                      encoding="utf-8") as handle:
                md = handle.read()
            self.assertIn("## Per-skill groups", md)
            self.assertIn("`research-skill`", md)
            self.assertIn("`thin-skill`", md)
            thin = [ln for ln in md.splitlines() if "`thin-skill`" in ln][0]
            self.assertIn("rejected", thin)
            self.assertIn("(unvalidated)", thin)
            accepted = [ln for ln in md.splitlines() if "`research-skill`" in ln][0]
            self.assertNotIn("(unvalidated)", accepted)

    def test_report_md_keeps_untrusted_group_text_inside_one_table_row(self):
        report = SleepReport(
            night=1,
            project="/repo/example",
            skill_groups=[SkillGroupReport(
                skill_name="skill|`one\nnext",
                status="failed",
                reason="backend `bad`\nline | broken",
            )],
        )
        md = _render_report_md(
            report,
            {"backend": "mock", "replay_mode": "deterministic"},
        )
        row = [line for line in md.splitlines() if "skill&#124;" in line][0]
        self.assertEqual(row.count("|"), 7)
        self.assertIn("skill&#124;&#96;one next", row)
        self.assertIn("backend &#96;bad&#96; line &#124; broken", row)

    def test_report_md_sanitizes_every_untrusted_prose_field(self):
        hostile = "first\n## forged <script>x</script> \x1b[31m\u202e [link](javascript:x)"
        edit = EditRecord(
            target=hostile,
            op=hostile,
            content=hostile,
            anchor=hostile,
            rationale=hostile,
        )
        report = SleepReport(
            night=1,
            project=hostile,
            gate_action=hostile,
            edits=[edit],
            rejected_edits=[edit],
            unmatched_edits=[edit],
            notes=[hostile],
        )
        md = _render_report_md(
            report,
            {"backend": hostile, "replay_mode": hostile},
        )
        self.assertNotIn("\x1b", md)
        self.assertNotIn("\u202e", md)
        self.assertNotIn("<script>", md)
        self.assertNotIn("\n## forged", md)
        self.assertNotIn("[link](javascript:x)", md)
        self.assertIn("&lt;script&gt;x&lt;/script&gt;", md)

    def test_report_md_has_no_group_section_when_the_feature_is_off(self):
        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=os.path.join(home, ".claude"),
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())
            with open(os.path.join(outcome.staging_dir, "report.md"),
                      encoding="utf-8") as handle:
                self.assertNotIn("## Per-skill groups", handle.read())

    def test_group_rows_survive_into_the_staged_report_json(self):
        from skillopt_sleep.__main__ import _report_payload

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(
                claude_home, "research-skill", "programming-skill"
            )
            cfg = load_config(
                invoked_project=proj, projects="invoked", backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned", auto_adopt=False,
                multi_skill_report=True,
            )
            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())
            report_json = os.path.join(outcome.staging_dir, "report.json")
            self.assertTrue(os.path.exists(report_json))
            with open(report_json, encoding="utf-8") as handle:
                payload = json.load(handle)
            # Persisted, not merely present on the in-memory object.
            self.assertTrue(payload.get("skill_groups"))
            self.assertIn(payload["skill_groups"][0]["skill_name"],
                          {"research-skill", "programming-skill"})
            cli_payload = _report_payload(outcome.report, outcome)
            self.assertEqual(
                set(cli_payload["staged_skills"]),
                {"research-skill", "programming-skill"},
            )
            self.assertEqual(
                {row["skill_name"] for row in cli_payload["skill_groups"]},
                {"research-skill", "programming-skill"},
            )

    def test_group_runs_inherit_dream_gate_budget_and_scoped_recall_config(self):
        """The fan-out must be the configured dream pipeline, not a side path."""
        from dataclasses import replace

        from skillopt_sleep.dream import dream_consolidate as real_dream_consolidate
        from skillopt_sleep.state import SleepState

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            self._write_live_skills(
                claude_home,
                "research-skill",
                "programming-skill",
            )
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned",
                auto_adopt=False,
                multi_skill_report=True,
                recall_k=7,
                dream_rollouts=3,
                dream_factor=2,
                edit_budget=6,
                gate_metric="mixed",
                gate_mixed_weight=0.37,
                gate_no_regression=True,
                gate_mode="off",
                evolve_skill=True,
                evolve_memory=True,
            )
            tonight = self._hinted_tasks()
            research_history = replace(
                tonight[0],
                id="history-research",
                skill_hint="research-skill",
            )
            programming_seed = next(
                task for task in tonight
                if task.skill_hint == "programming-skill"
            )
            programming_history = replace(
                programming_seed,
                id="history-programming",
                skill_hint="programming-skill",
            )
            state = SleepState.load(cfg.state_path)
            state.add_to_archive([
                research_history.to_dict(),
                programming_history.to_dict(),
            ])
            state.save()

            calls = []

            def _spy(backend, tasks, skill, memory, **kwargs):
                calls.append({
                    "hints": {task.skill_hint for task in tasks},
                    "kwargs": dict(kwargs),
                })
                # Keep this regression fast while preserving the exact
                # arguments observed at the public orchestration boundary.
                safe = dict(kwargs)
                safe.update(recall_k=0, dream_rollouts=1, dream_factor=0)
                return real_dream_consolidate(
                    backend,
                    tasks,
                    skill,
                    memory,
                    **safe,
                )

            with mock.patch(
                "skillopt_sleep.cycle.dream_consolidate",
                side_effect=_spy,
            ):
                run_sleep_cycle(cfg, seed_tasks=tonight)

            self.assertEqual(len(calls), 3)
            aggregate = calls[0]
            group_calls = calls[1:]
            self.assertEqual(
                aggregate["hints"],
                {"research-skill", "programming-skill"},
            )
            self.assertTrue(aggregate["kwargs"]["evolve_memory"])
            self.assertEqual(
                {
                    task.skill_hint
                    for task in aggregate["kwargs"]["history_tasks"]
                },
                {"research-skill", "programming-skill"},
            )

            expected = {
                "recall_k": 7,
                "dream_rollouts": 3,
                "dream_factor": 2,
                "edit_budget": 6,
                "gate_metric": "mixed",
                "gate_mixed_weight": 0.37,
                "gate_no_regression": True,
                "gate_mode": "off",
                "evolve_skill": True,
            }
            self.assertEqual(
                {next(iter(call["hints"])) for call in group_calls},
                {"research-skill", "programming-skill"},
            )
            for call in group_calls:
                kwargs = call["kwargs"]
                for key, value in expected.items():
                    self.assertEqual(kwargs[key], value, key)
                self.assertFalse(kwargs["evolve_memory"])
                hint = next(iter(call["hints"]))
                self.assertEqual(
                    {task.skill_hint for task in kwargs["history_tasks"]},
                    {hint},
                )

    def test_managed_and_fanout_proposals_never_target_the_same_live_file(self):
        from skillopt_sleep.staging import staged_skills

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            research_live = os.path.join(
                claude_home,
                "skills",
                "research-skill",
                "SKILL.md",
            )
            programming_live = os.path.join(
                claude_home,
                "skills",
                "programming-skill",
                "SKILL.md",
            )
            os.makedirs(os.path.dirname(research_live), exist_ok=True)
            os.makedirs(os.path.dirname(programming_live), exist_ok=True)
            with open(research_live, "w", encoding="utf-8") as handle:
                handle.write("# research baseline\n")
            with open(programming_live, "w", encoding="utf-8") as handle:
                handle.write("# programming baseline\n")
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=claude_home,
                target_skill_path=research_live,
                managed_skill_name="skillopt-sleep-learned",
                auto_adopt=False,
                multi_skill_report=True,
                gate_mode="off",
            )

            outcome = run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())

            self.assertEqual(
                [row["skill_name"] for row in staged_skills(outcome.staging_dir)],
                ["programming-skill"],
            )
            self.assertTrue(any(
                "research-skill" in note
                and "same live target as the managed skill" in note
                for note in outcome.report.notes
            ))
            with open(
                os.path.join(outcome.staging_dir, "manifest.json"),
                encoding="utf-8",
            ) as handle:
                manifest = json.load(handle)
            self.assertFalse(manifest["has_skill"])
            self.assertTrue(manifest["has_managed_skill"])
            self.assertEqual(
                manifest["legacy"]["skill"]["live_realpath"],
                os.path.realpath(research_live),
            )

    def test_single_contained_symlink_alias_is_reported_but_not_staged(self):
        from dataclasses import replace

        from skillopt_sleep.staging import staged_skills

        with tempfile.TemporaryDirectory() as proj, tempfile.TemporaryDirectory() as home:
            claude_home = os.path.join(home, ".claude")
            skills_root = os.path.join(claude_home, "skills")
            real_dir = os.path.join(skills_root, "real-skill")
            alias_dir = os.path.join(skills_root, "alias-skill")
            os.makedirs(real_dir, exist_ok=True)
            with open(
                os.path.join(real_dir, "SKILL.md"),
                "w",
                encoding="utf-8",
            ) as handle:
                handle.write("# real baseline\n")
            try:
                os.symlink(real_dir, alias_dir)
            except OSError:
                self.skipTest("symlinks unavailable")
            tasks = [
                replace(task, skill_hint="alias-skill")
                for task in assign_splits(
                    researcher_persona(),
                    holdout_fraction=0.34,
                    seed=42,
                )
            ]
            cfg = load_config(
                invoked_project=proj,
                projects="invoked",
                backend="mock",
                claude_home=claude_home,
                managed_skill_name="skillopt-sleep-learned",
                auto_adopt=False,
                multi_skill_report=True,
                gate_mode="off",
            )

            outcome = run_sleep_cycle(cfg, seed_tasks=tasks)

            self.assertEqual(staged_skills(outcome.staging_dir), [])
            self.assertTrue(any(
                "alias-skill" in note
                and "is not alias-skill/SKILL.md" in note
                for note in outcome.report.notes
            ))
            with open(
                os.path.join(outcome.staging_dir, "report.md"),
                encoding="utf-8",
            ) as handle:
                self.assertIn("alias-skill", handle.read())

    def test_group_control_flow_exceptions_never_publish_or_advance_a_night(self):
        from skillopt_sleep.backend import CursorBackendError
        from skillopt_sleep.handoff_backend import PendingCalls
        from skillopt_sleep.staging import latest_staging

        cases = (
            PendingCalls({"group-call": {"prompt": "continue", "max_tokens": 20}}),
            CursorBackendError("group backend authentication failed"),
        )
        for failure in cases:
            with self.subTest(failure=type(failure).__name__), (
                tempfile.TemporaryDirectory()
            ) as proj, tempfile.TemporaryDirectory() as home:
                claude_home = os.path.join(home, ".claude")
                self._write_live_skills(
                    claude_home,
                    "research-skill",
                    "programming-skill",
                )
                cfg = load_config(
                    invoked_project=proj,
                    projects="invoked",
                    backend="mock",
                    claude_home=claude_home,
                    managed_skill_name="skillopt-sleep-learned",
                    auto_adopt=False,
                    multi_skill_report=True,
                )

                with mock.patch(
                    "skillopt_sleep.cycle.consolidate_groups",
                    side_effect=failure,
                ), self.assertRaises(type(failure)):
                    run_sleep_cycle(cfg, seed_tasks=self._hinted_tasks())

                self.assertIsNone(latest_staging(proj))
                self.assertFalse(os.path.exists(cfg.state_path))
