"""A codex_exec rollout that times out must keep Codex's output as text.

On POSIX, ``subprocess.run(..., text=True, timeout=...)`` raises a
``TimeoutExpired`` whose ``stdout``/``stderr`` are still bytes (or None). The
timeout handler saved them to codex_raw.txt as they were: with one stream of
output and no earlier turn, the write raised ``TypeError: write() argument must
be str, not bytes``, so the rollout failed with that instead of the timeout and
the trace stayed empty; otherwise they were saved as ``b'...'`` text.
"""

from __future__ import annotations

import subprocess

import pytest

from skillopt.model import backend_config, codex_harness

# Codex prints its banner and the prompt to stderr before the turn starts, and
# writes the answer to stdout only at the end, so a run cut off by the timeout
# has output on stderr only.
CODEX_STDERR = "OpenAI Codex v0.142.0\n--------\nuser\nWhat is the capital of Côte d'Ivoire?\n".encode()


@pytest.fixture
def codex_cli(monkeypatch):
    monkeypatch.setattr(backend_config, "CODEX_EXEC_USE_SDK", "cli")
    monkeypatch.setattr(backend_config, "CODEX_EXEC_PATH", "codex")

    def fake_run(cmd, **kwargs):
        # What CPython raises on POSIX: the captured output is not decoded, and
        # a stream with nothing read yet is None.
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], output=None, stderr=CODEX_STDERR)

    monkeypatch.setattr(codex_harness.subprocess, "run", fake_run)


def _run_until_timeout(tmp_path) -> str:
    work_dir = tmp_path / "q1" / "codex_exec"
    work_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(subprocess.TimeoutExpired):
        codex_harness.run_codex_exec(
            work_dir=str(work_dir), prompt="Answer.", model="", timeout=5, sandbox="workspace-write"
        )
    return (tmp_path / "q1" / "codex_raw.txt").read_text(encoding="utf-8")


def test_timeout_is_raised_and_the_output_saved(tmp_path, codex_cli):
    assert _run_until_timeout(tmp_path) == CODEX_STDERR.decode()


def test_timeout_after_an_earlier_turn_saves_text(tmp_path, codex_cli):
    (tmp_path / "q1").mkdir()
    (tmp_path / "q1" / "codex_raw.txt").write_text("turn 1 trace\n", encoding="utf-8")

    raw = _run_until_timeout(tmp_path)

    assert raw == "turn 1 trace\n\n\n===== TURN BREAK =====\n\n" + CODEX_STDERR.decode()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(b"caf\xc3\xa9", "café"), (b"\xff", "\N{REPLACEMENT CHARACTER}"), ("already text", "already text"), (None, "")],
)
def test_timeout_output_text(value, expected):
    # Windows' communicate() already decodes, so str passes through unchanged.
    assert codex_harness._timeout_output_text(value) == expected
