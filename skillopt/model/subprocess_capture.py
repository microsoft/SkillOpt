"""Subprocess execution without inherited-pipe hangs."""
from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Mapping, Sequence


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _timeout_exception_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    return _normalize_newlines(text)


def _read_text(handle) -> str:
    """Decode like text=True would: UTF-8 with universal newlines."""
    handle.seek(0)
    text = handle.read().decode("utf-8", errors="replace")
    return _normalize_newlines(text)


def run_with_file_capture(
    command: Sequence[str],
    *,
    input_text: str,
    timeout: float | None,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a UTF-8 command whose descendants may inherit its output handles.

    ``capture_output=True`` waits for every inherited pipe writer to close.
    Codex can launch long-lived MCP/plugin children, so the main CLI may exit
    while those children still hold the pipe open. Regular files preserve the
    output without making the parent wait for descendant process lifetime.
    """
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            completed = subprocess.run(
                list(command),
                input=input_text,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=stdout_file,
                stderr=stderr_file,
                timeout=timeout,
                cwd=cwd,
                env=dict(env) if env is not None else None,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _read_text(stdout_file)
            stderr = _read_text(stderr_file)
            if not stdout:
                stdout = _timeout_exception_text(
                    getattr(exc, "stdout", None) or getattr(exc, "output", None)
                )
            if not stderr:
                stderr = _timeout_exception_text(getattr(exc, "stderr", None))
            raise subprocess.TimeoutExpired(
                exc.cmd,
                timeout,
                output=stdout,
                stderr=stderr,
            ) from exc

        stdout = _read_text(stdout_file)
        stderr = _read_text(stderr_file)
        return completed.returncode, stdout, stderr
