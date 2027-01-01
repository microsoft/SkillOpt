from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from skillopt.model.subprocess_capture import run_with_file_capture


def _stop_process(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)


def test_run_with_file_capture_ignores_inherited_output_handles(tmp_path: Path) -> None:
    pid_path = tmp_path / "grandchild.pid"
    child_code = (
        "import pathlib, subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid), encoding='utf-8'); "
        "print('parent-finished', flush=True)"
    )
    grandchild_pid = None

    try:
        started = time.monotonic()
        returncode, stdout, stderr = run_with_file_capture(
            [sys.executable, "-c", child_code, str(pid_path)],
            input_text="",
            timeout=10,
        )
        elapsed = time.monotonic() - started
        grandchild_pid = int(pid_path.read_text(encoding="utf-8"))

        assert elapsed < 5.0
        assert returncode == 0
        assert stdout == "parent-finished\n"
        assert stderr == ""
    finally:
        if grandchild_pid is not None:
            _stop_process(grandchild_pid)


def test_run_with_file_capture_normalizes_output_newlines() -> None:
    child_code = (
        "import sys; "
        "sys.stdout.buffer.write(b'one\\r\\ntwo\\rthree\\n'); "
        "sys.stderr.buffer.write(b'four\\r\\nfive\\rsix\\n')"
    )

    returncode, stdout, stderr = run_with_file_capture(
        [sys.executable, "-c", child_code],
        input_text="",
        timeout=10,
    )

    assert returncode == 0
    assert stdout == "one\ntwo\nthree\n"
    assert stderr == "four\nfive\nsix\n"


def test_run_with_file_capture_preserves_timeout_text_and_original_budget() -> None:
    timeout = 0.2
    try:
        run_with_file_capture(
            [
                sys.executable,
                "-c",
                (
                    "import sys, time; "
                    "sys.stdout.buffer.write(b'ready\\r\\n'); "
                    "sys.stderr.buffer.write(b'waiting\\r\\n'); "
                    "sys.stdout.buffer.flush(); "
                    "sys.stderr.buffer.flush(); "
                    "time.sleep(5)"
                ),
            ],
            input_text="",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        assert exc.timeout == timeout
        assert "timed out after 0.2 seconds" in str(exc)
        assert exc.stdout == "ready\n"
        assert exc.stderr == "waiting\n"
    else:
        raise AssertionError("expected TimeoutExpired")
