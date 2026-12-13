"""Subprocess execution without inherited-pipe hangs."""
from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Mapping, Sequence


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
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read().decode("utf-8", errors="replace")
            stderr = stderr_file.read().decode("utf-8", errors="replace")
            raise subprocess.TimeoutExpired(
                exc.cmd,
                exc.timeout,
                output=stdout,
                stderr=stderr,
            ) from exc

        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read().decode("utf-8", errors="replace")
        stderr = stderr_file.read().decode("utf-8", errors="replace")
        return completed.returncode, stdout, stderr
