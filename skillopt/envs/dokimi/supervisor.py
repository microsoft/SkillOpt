# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Own the CLI even if the training process is killed. Linux Docker runner only."""
from __future__ import annotations

import os
import re
import select
import signal
import subprocess
import sys
import tempfile


def _stop_group(process: subprocess.Popen) -> None:
    # The CLI handles TERM and stops its own nested process groups. Its leader
    # can exit before the rest of the group, so always check for survivors.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], text=True, stdout=subprocess.PIPE,
                          timeout=10, check=True).stdout


def _networks() -> set[str]:
    return set(_docker("network", "ls", "--filter", "label=dokimi.run",
                       "--format", '{{.Label "dokimi.run"}}').splitlines())


def _cleanup(pid: int, tasks: list[str], existing: set[str]) -> None:
    # Pinned Dokimi creates its labelled network before any of the containers.
    # Never remove a previous run or sweep every Dokimi user on the daemon.
    for label in _networks() - existing:
        match = re.fullmatch(r"dokimi-run-(.+)-([0-9]+)-[a-f0-9]{6}", label)
        if not match or match[1] not in tasks or int(match[2]) != pid:
            continue
        ids = _docker("ps", "-aq", "--filter", f"label=dokimi.run={label}").split()
        if ids:
            _docker("rm", "-f", *ids)
        _docker("network", "rm", f"dokimi-net-{label}")


def main(argv: list[str]) -> int:
    tasks = argv[0].split(",") if argv[0] else []
    existing = _networks() if tasks else set()
    # SIGTERM can bypass the CLI's own cleanup of Docker --env-file secrets.
    with tempfile.TemporaryDirectory(prefix="skillopt-dokimi-") as scratch, subprocess.Popen(
        argv[1:], stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "TMPDIR": scratch},
    ) as cli:
        try:
            while cli.poll() is None:
                # Only the SkillOpt parent holds the write end. EOF covers a
                # timeout, Ctrl-C, SIGTERM and even SIGKILL of that parent.
                if select.select([sys.stdin], [], [], 0.2)[0]:
                    return 1
            return cli.returncode
        finally:
            if cli.returncode != 0:
                _stop_group(cli)
            if tasks and cli.returncode:
                _cleanup(cli.pid, tasks, existing)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
