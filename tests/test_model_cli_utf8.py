"""Model CLIs read and print UTF-8, whatever the encoding of the system is.

For text pipes, Python uses the encoding of the locale. On Windows that is the
ANSI code page: a prompt with a character it doesn't contain never reached the
CLI, and replies were garbled.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from skillopt.model import backend_config, codex_harness
from skillopt_sleep.backend import ClaudeCliBackend
from skillopt_sleep.types import TaskRecord

TEXT = "Price → 5 € — for “Jürgen”"

# Answers with the prompt, like a CLI that decodes and prints UTF-8
CLI = """
import json, sys

prompt = sys.stdin.buffer.read().decode("utf-8") or sys.argv[-1]
if "--help" in sys.argv:
    prompt = "  --safe-mode  Start without “customizations”"
elif "stream-json" in sys.argv:
    prompt = json.dumps({"type": "result", "result": prompt}, ensure_ascii=False)
sys.stdout.buffer.write(prompt.encode("utf-8"))
"""


@pytest.fixture(autouse=True)
def cli(tmp_path, monkeypatch):
    script = tmp_path / "cli.py"
    script.write_text(CLI, encoding="utf-8")
    real_run = subprocess.run

    def run(cmd, **kwargs):
        kwargs.setdefault("encoding", "cp1252")  # the default on a Western European Windows
        if "input" not in kwargs:
            kwargs["stdin"] = subprocess.DEVNULL
        return real_run([sys.executable, str(script), *cmd[1:]], **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def _sleep_call(work_dir):
    return ClaudeCliBackend()._call(TEXT)


def _sleep_attempt_with_tools(work_dir):
    task = TaskRecord(id="t1", project="/p", intent=TEXT)
    return ClaudeCliBackend().attempt_with_tools(task, "", "", ["search"])[0]


def _claude_code_exec(work_dir):
    return codex_harness._run_claude_code_cli_exec(
        work_dir=work_dir, prompt=TEXT, model="", timeout=30,
    )[0]


def _cursor_exec(work_dir):
    return codex_harness.run_cursor_exec(
        work_dir=work_dir, prompt=TEXT, model="", timeout=30, sandbox="disabled",
    )[0]


@pytest.mark.parametrize(
    "call", [_sleep_call, _sleep_attempt_with_tools, _claude_code_exec, _cursor_exec],
)
def test_prompt_and_reply_are_utf8(call, tmp_path, monkeypatch):
    monkeypatch.setattr(backend_config, "EXEC_EMPTY_RESPONSE_RETRIES", 0)

    assert TEXT in call(str(tmp_path))


def test_isolation_probe_reads_utf8_help(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")

    assert ClaudeCliBackend()._isolation_flag() == "--safe-mode"
