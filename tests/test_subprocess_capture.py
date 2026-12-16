from __future__ import annotations

import subprocess
import sys
import time

from skillopt.model.subprocess_capture import run_with_file_capture


def test_run_with_file_capture_ignores_inherited_output_handles() -> None:
    child_code = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)']); "
        "print('parent-finished', flush=True)"
    )

    started = time.monotonic()
    returncode, stdout, stderr = run_with_file_capture(
        [sys.executable, "-c", child_code],
        input_text="",
        timeout=10,
    )

    assert time.monotonic() - started < 1.5
    assert returncode == 0
    assert stdout.strip() == "parent-finished"
    assert stderr == ""


def test_run_with_file_capture_preserves_timeout_output() -> None:
    try:
        run_with_file_capture(
            [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(5)"],
            input_text="",
            timeout=0.2,
        )
    except subprocess.TimeoutExpired as exc:
        assert "started" in str(exc.stdout)
    else:
        raise AssertionError("expected TimeoutExpired")
