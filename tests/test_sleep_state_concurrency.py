"""Only one cycle may read/update/save a shared state at a time."""
import errno
import json
import multiprocessing
import os
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillopt_sleep import state as state_module
from skillopt_sleep.state import (
    DEFAULT_LOCK_TIMEOUT,
    SleepState,
    StateBusyError,
    harvest_cursor_key,
    lock_timeout_for,
)


def update_project(path, project, ready_send, release_recv, timeout=0.0, poll_interval=0.02, stderr_path=""):
    stderr_handle = None
    try:
        if stderr_path:
            stderr_handle = open(stderr_path, "w", encoding="utf-8")
            sys.stderr = stderr_handle
        with SleepState.lock(path, timeout=timeout, poll_interval=poll_interval):
            state = SleepState.load(path)
            if ready_send is not None:
                ready_send.send(True)
                ready_send.close()
            if release_recv is not None:
                assert release_recv.poll(10)
                release_recv.recv()
                release_recv.close()
            state.set_last_harvest(project, "2026-01-01T00:00:00", "codex")
            state.record_night({"project": project})
            state.save()
    except StateBusyError:
        raise SystemExit(75)
    finally:
        if stderr_handle is not None:
            stderr_handle.flush()
            stderr_handle.close()


def exit_holding_lock(path):
    with SleepState.lock(path, timeout=0):
        os._exit(3)


def _close_pipes(*pipes):
    for conn in pipes:
        try:
            conn.close()
        except OSError:
            pass


def _cleanup_children(children):
    for child in children:
        if child.pid is not None:
            if child.is_alive():
                child.terminate()
            child.join(5)


def test_process_exit_releases_lock_without_changing_state(tmp_path):
    path = tmp_path / "state.json"
    original = b'{"night": 4}'
    path.write_bytes(original)
    process = multiprocessing.get_context("spawn").Process(
        target=exit_holding_lock, args=(str(path),)
    )
    try:
        process.start()
        process.join(10)
        assert process.exitcode == 3
        with SleepState.lock(str(path), timeout=0):
            assert path.read_bytes() == original
    finally:
        _cleanup_children([process])


def test_two_projects_wait_and_serialise_without_dev_shm(tmp_path):
    context = multiprocessing.get_context("spawn")
    path = str(tmp_path / "state.json")
    stderr_path = tmp_path / "second.stderr"
    ready_recv, ready_send = context.Pipe(duplex=False)
    release_recv, release_send = context.Pipe(duplex=False)
    first = context.Process(
        target=update_project,
        args=(path, "first", ready_send, release_recv, 0.0, 0.02, ""),
    )
    second = context.Process(
        target=update_project,
        args=(path, "second", None, None, 10.0, 0.02, str(stderr_path)),
    )
    children = [first, second]
    try:
        first.start()
        assert ready_recv.poll(10)
        assert ready_recv.recv() is True

        second.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if stderr_path.exists() and "waiting for another sleep cycle" in stderr_path.read_text(encoding="utf-8"):
                break
            time.sleep(0.02)
        assert "waiting for another sleep cycle" in stderr_path.read_text(encoding="utf-8")
        assert second.is_alive()

        release_send.send(True)
        first.join(10)
        second.join(10)
        assert first.exitcode == 0
        assert second.exitcode == 0

        stderr_text = stderr_path.read_text(encoding="utf-8")
        assert stderr_text.count("waiting for another sleep cycle") == 1

        saved = SleepState.load(path)
        assert set(saved.data["last_harvest"]) == {
            harvest_cursor_key("first", "codex"),
            harvest_cursor_key("second", "codex"),
        }
        assert [row["project"] for row in saved.data["history"]] == ["first", "second"]
    finally:
        try:
            release_send.send(True)
        except OSError:
            pass
        _cleanup_children(children)
        _close_pipes(ready_recv, ready_send, release_recv, release_send)


def test_two_projects_refuse_overlap_then_preserve_both_updates(tmp_path):
    context = multiprocessing.get_context("spawn")
    path = str(tmp_path / "state.json")
    ready_recv, ready_send = context.Pipe(duplex=False)
    release_recv, release_send = context.Pipe(duplex=False)
    first = context.Process(
        target=update_project,
        args=(path, "first", ready_send, release_recv, 0.0, 0.02, ""),
    )
    children = [first]
    try:
        first.start()
        assert ready_recv.poll(10)
        assert ready_recv.recv() is True

        second = context.Process(
            target=update_project,
            args=(path, "second", None, None, 0.0, 0.02, ""),
        )
        children.append(second)
        second.start()
        second.join(10)
        assert second.exitcode == 75

        release_send.send(True)
        first.join(10)
        assert first.exitcode == 0

        retry = context.Process(
            target=update_project,
            args=(path, "second", None, None, 0.0, 0.02, ""),
        )
        children.append(retry)
        retry.start()
        retry.join(10)
        assert retry.exitcode == 0

        saved = SleepState.load(path)
        assert set(saved.data["last_harvest"]) == {
            harvest_cursor_key("first", "codex"),
            harvest_cursor_key("second", "codex"),
        }
        assert [row["project"] for row in saved.data["history"]] == ["first", "second"]
    finally:
        try:
            release_send.send(True)
        except OSError:
            pass
        _cleanup_children(children)
        _close_pipes(ready_recv, ready_send, release_recv, release_send)


def test_lock_timeout_logs_once_and_raises_state_busy_error(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "state.json")
    now = [100.0]
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(round(seconds, 6))
        now[0] += seconds

    monkeypatch.setattr(state_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(state_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(
        state_module,
        "_try_lock",
        lambda _fd: (_ for _ in ()).throw(OSError(errno.EAGAIN, "temporarily unavailable")),
    )

    with pytest.raises(StateBusyError, match="busy"):
        with SleepState.lock(path, timeout=0.5, poll_interval=0.2):
            pytest.fail("lock should not have been acquired")

    assert sleeps == [0.2, 0.2, 0.1]
    assert capsys.readouterr().err.count("waiting for another sleep cycle") == 1

    sleeps.clear()
    with pytest.raises(StateBusyError, match="busy"):
        with SleepState.lock(path, timeout=0.0, poll_interval=0.2):
            pytest.fail("zero-timeout lock should fail immediately")

    assert sleeps == []
    assert capsys.readouterr().err == ""


def test_lock_waits_then_acquires_when_contention_clears(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "state.json")
    now = [10.0]
    sleeps = []
    attempts = [0]
    unlocked = []

    def fake_try_lock(_fd):
        attempts[0] += 1
        if attempts[0] <= 2:
            raise OSError(errno.EWOULDBLOCK, "busy")

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(state_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(state_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(state_module, "_try_lock", fake_try_lock)
    monkeypatch.setattr(state_module, "_unlock", lambda fd: unlocked.append(fd))

    with SleepState.lock(path, timeout=1.0, poll_interval=0.1):
        assert attempts[0] == 3

    assert sleeps == [0.1, 0.1]
    assert len(unlocked) == 1
    assert capsys.readouterr().err.count("waiting for another sleep cycle") == 1


@pytest.mark.parametrize("is_windows", [False, True])
@pytest.mark.parametrize("err_code", [errno.ENOLCK, errno.ENOSPC])
def test_lock_re_raises_non_contention_oserror(tmp_path, monkeypatch, capsys, is_windows, err_code):
    path = str(tmp_path / "state.json")
    sleeps = []
    monkeypatch.setattr(state_module, "_is_windows", lambda: is_windows)
    monkeypatch.setattr(state_module.time, "sleep", lambda s: sleeps.append(s))

    def fail_lock(*_args):
        raise OSError(err_code, "lock subsystem error")

    if is_windows:
        fake_msvcrt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=fail_lock)
        monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    else:
        fake_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=fail_lock)
        monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)

    with pytest.raises(OSError) as excinfo:
        with SleepState.lock(path, timeout=5.0, poll_interval=0.1):
            pytest.fail("lock should have re-raised non-contention OSError")

    assert not isinstance(excinfo.value, StateBusyError)
    assert excinfo.value.errno == err_code
    assert sleeps == []
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("is_windows", "err_code"),
    [
        (False, errno.EAGAIN),
        (False, errno.EWOULDBLOCK),
        (False, errno.EACCES),
        (True, errno.EACCES),
        (True, getattr(errno, "EDEADLOCK", errno.EDEADLK)),
        (True, errno.EAGAIN),
        (True, errno.EWOULDBLOCK),
    ],
)
def test_lock_maps_platform_contention_errnos_and_unlocks(tmp_path, monkeypatch, is_windows, err_code):
    path = str(tmp_path / "state.json")
    calls = []
    now = [0.0]

    def fake_sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(state_module, "_is_windows", lambda: is_windows)
    monkeypatch.setattr(state_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(state_module.time, "sleep", fake_sleep)

    if is_windows:
        def fake_locking(fd, mode, nbytes):
            calls.append((mode, nbytes))
            if mode == 2 and len(calls) == 1:
                raise OSError(err_code, "contended")

        fake_msvcrt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=fake_locking)
        monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    else:
        def fake_flock(fd, op):
            calls.append(op)
            if op == (2 | 4) and len(calls) == 1:
                raise OSError(err_code, "contended")

        fake_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=fake_flock)
        monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)

    with SleepState.lock(path, timeout=1.0, poll_interval=0.1):
        pass

    if is_windows:
        assert calls == [(2, 1), (2, 1), (0, 1)]
    else:
        assert calls == [2 | 4, 2 | 4, 8]


@pytest.mark.parametrize("bad_timeout", [-1, -0.01, True, False, "soon", float("inf"), float("nan")])
def test_lock_rejects_invalid_timeout(tmp_path, bad_timeout):
    path = tmp_path / "state.json"
    with pytest.raises(ValueError, match="lock_timeout"):
        with SleepState.lock(str(path), timeout=bad_timeout):
            pass
    assert not (tmp_path / "state.json.lock").exists()


@pytest.mark.parametrize("bad_poll", [0, -0.1, True, "fast", float("inf"), float("nan")])
def test_lock_rejects_invalid_poll_interval(tmp_path, bad_poll):
    path = tmp_path / "state.json"
    with pytest.raises(ValueError, match="poll_interval"):
        with SleepState.lock(str(path), timeout=1.0, poll_interval=bad_poll):
            pass
    assert not (tmp_path / "state.json.lock").exists()


def test_lock_timeout_for_config_resolution():
    from skillopt_sleep.config import load_config

    assert lock_timeout_for(load_config()) == DEFAULT_LOCK_TIMEOUT
    assert lock_timeout_for(load_config(lock_timeout=12.5)) == 12.5
    assert lock_timeout_for(load_config(lock_timeout=0)) == 0
    cfg = load_config()
    cfg.data["lock_timeout"] = None
    assert lock_timeout_for(cfg) == DEFAULT_LOCK_TIMEOUT
    assert lock_timeout_for(SimpleNamespace(state_path="state.json")) == DEFAULT_LOCK_TIMEOUT


def test_lock_releases_after_exception(tmp_path):
    path = str(tmp_path / "state.json")
    with pytest.raises(ValueError):
        with SleepState.lock(path, timeout=0):
            raise ValueError("synthetic cycle failure")
    with SleepState.lock(path, timeout=0):
        SleepState.load(path).save()


def test_save_fsyncs_before_replace_and_sets_private_mode(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    state = SleepState.load(str(path))
    state.begin_night()

    events = []
    real_fsync = os.fsync
    real_replace = os.replace

    def tracking_fsync(fd):
        events.append("fsync")
        real_fsync(fd)

    def tracking_replace(src, dst):
        events.append("replace")
        assert json.loads(Path(src).read_text(encoding="utf-8"))["night"] == 1
        real_replace(src, dst)

    monkeypatch.setattr(state_module.os, "fsync", tracking_fsync)
    monkeypatch.setattr(state_module.os, "replace", tracking_replace)

    state.save()

    assert events == ["fsync", "replace"]
    assert SleepState.load(str(path)).night == 1
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("failure", ["dump", "fsync", "replace"])
def test_interrupted_save_preserves_prior_state_and_other_tempfiles(tmp_path, monkeypatch, failure):
    path = tmp_path / "state.json"
    path.write_text('{"night": 4}', encoding="utf-8")
    other = tmp_path / "state.json.tmp"
    other.write_bytes(b"another writer's file")
    state = SleepState.load(str(path))
    state.begin_night()

    def fail(*args, **kwargs):
        raise OSError("synthetic interrupted save")

    monkeypatch.setattr(state_module.json if failure == "dump" else state_module.os, failure, fail)
    with pytest.raises(OSError, match="interrupted save"):
        state.save()
    assert path.read_text(encoding="utf-8") == '{"night": 4}'
    assert other.read_bytes() == b"another writer's file"
    assert set(tmp_path.iterdir()) == {path, other}


def test_cycle_and_handoff_share_the_transaction_lock_and_dry_run_skips_it(tmp_path, monkeypatch):
    from skillopt_sleep import __main__ as cli
    from skillopt_sleep import cycle

    cfg = SimpleNamespace(state_path=str(tmp_path / "state.json"))
    marker = object()

    def locked(*args, **kwargs):
        with pytest.raises(StateBusyError, match="busy"):
            with SleepState.lock(cfg.state_path, timeout=0):
                pytest.fail("writer started without the shared lock")
        return marker

    monkeypatch.setattr(cycle, "_run_sleep_cycle", locked)
    monkeypatch.setattr(cli, "_handoff_mine_and_pin_locked", locked)
    assert cycle.run_sleep_cycle(cfg) is marker
    assert cli._handoff_mine_and_pin(cfg, None, None, "synthetic", False) is marker

    # Dry-run never saves state, so it neither takes nor blocks on the lock.
    dry_cfg = SimpleNamespace(state_path=str(tmp_path / "dry" / "state.json"))
    monkeypatch.setattr(cycle, "_run_sleep_cycle", lambda *args, **kwargs: marker)
    monkeypatch.setattr(cli, "_handoff_mine_and_pin_locked", lambda *args, **kwargs: marker)
    assert cycle.run_sleep_cycle(dry_cfg, dry_run=True) is marker
    assert cli._handoff_mine_and_pin(dry_cfg, None, None, "synthetic", True) is marker
    assert not (tmp_path / "dry" / "state.json.lock").exists()

    with SleepState.lock(cfg.state_path, timeout=0):
        assert cycle.run_sleep_cycle(cfg, dry_run=True) is marker
        assert cli._handoff_mine_and_pin(cfg, None, None, "synthetic", True) is marker


def test_cli_run_reports_busy_with_exit_75_and_dry_run_proceeds(tmp_path, capsys):
    from skillopt_sleep.__main__ import EX_TEMPFAIL, main
    from skillopt_sleep.config import load_config

    proj = str(tmp_path / "proj")
    os.makedirs(proj)
    claude_home = str(tmp_path / ".claude")
    os.makedirs(os.path.join(claude_home, "projects"))
    cfg = load_config(invoked_project=proj, claude_home=claude_home, backend="mock")

    with SleepState.lock(cfg.state_path, timeout=0):
        rc_text = main([
            "run", "--project", proj, "--claude-home", claude_home,
            "--backend", "mock", "--lock-timeout", "0",
        ])
        out_text = capsys.readouterr()
        assert rc_text == EX_TEMPFAIL == 75
        assert out_text.out == ""
        assert "[sleep] state busy:" in out_text.err
        assert "Traceback" not in out_text.err

        rc_json = main([
            "run", "--json", "--project", proj, "--claude-home", claude_home,
            "--backend", "mock", "--lock-timeout", "0",
        ])
        out_json = capsys.readouterr()
        assert rc_json == EX_TEMPFAIL == 75
        payload = json.loads(out_json.out)
        assert payload["ok"] is False
        assert payload["error"] == "state_busy"
        assert "busy" in payload["message"]
        assert "Traceback" not in out_json.err

        rc_handoff = main([
            "run", "--json", "--backend", "handoff", "--project", proj,
            "--claude-home", claude_home, "--lock-timeout", "0",
        ])
        out_handoff = capsys.readouterr()
        assert rc_handoff == EX_TEMPFAIL == 75
        assert json.loads(out_handoff.out)["error"] == "state_busy"

        rc_dry = main([
            "dry-run", "--json", "--project", proj, "--claude-home", claude_home,
            "--backend", "mock",
        ])
        out_dry = capsys.readouterr()
        assert rc_dry == 0
        assert json.loads(out_dry.out)["night"] == 1


def test_cli_rejects_invalid_lock_timeouts_before_writing_state(tmp_path, monkeypatch, capsys):
    from skillopt_sleep import config
    from skillopt_sleep.__main__ import main

    home = tmp_path / ".skillopt-sleep"
    home.mkdir()
    monkeypatch.setattr(config, "HOME_STATE_DIR", str(home))
    args = ["run", "--backend", "mock", "--project", str(tmp_path), "--claude-home", str(tmp_path / ".claude")]

    assert main([*args, "--lock-timeout", "-1"]) == 2
    text = capsys.readouterr()
    assert text.out == ""
    assert "[sleep] configuration error: lock_timeout" in text.err
    assert "Traceback" not in text.err

    (home / "config.json").write_text(json.dumps({"lock_timeout": 10**400}), encoding="utf-8")
    assert main([*args, "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["error"] == "configuration_error"
    assert "lock_timeout" in report["message"]
    assert not (home / "state.json.lock").exists()
    assert not (home / "state.json").exists()


def test_cli_run_reports_unreadable_state_cleanly(tmp_path, capsys):
    from skillopt_sleep.__main__ import main
    from skillopt_sleep.config import load_config

    proj = str(tmp_path / "proj")
    os.makedirs(proj)
    claude_home = str(tmp_path / ".claude")
    os.makedirs(os.path.join(claude_home, "projects"))
    cfg = load_config(invoked_project=proj, claude_home=claude_home, backend="mock")
    os.makedirs(os.path.dirname(cfg.state_path), exist_ok=True)
    Path(cfg.state_path).write_bytes(b"{not json")

    rc_text = main([
        "run", "--project", proj, "--claude-home", claude_home, "--backend", "mock",
    ])
    out_text = capsys.readouterr()
    assert rc_text == 1
    assert out_text.out == ""
    assert "[sleep] state unreadable:" in out_text.err
    assert "Traceback" not in out_text.err

    rc_json = main([
        "run", "--json", "--project", proj, "--claude-home", claude_home, "--backend", "mock",
    ])
    out_json = capsys.readouterr()
    assert rc_json == 1
    payload = json.loads(out_json.out)
    assert payload["ok"] is False
    assert payload["error"] == "state_unreadable"
    assert cfg.state_path in payload["message"]
    assert "Traceback" not in out_json.err

    rc_dry = main([
        "dry-run", "--json", "--project", proj, "--claude-home", claude_home, "--backend", "mock",
    ])
    out_dry = capsys.readouterr()
    assert rc_dry == 1
    assert json.loads(out_dry.out)["error"] == "state_unreadable"
    assert Path(cfg.state_path).read_bytes() == b"{not json"


def test_both_writer_routes_keep_source_checkpoints_and_prior_nights(tmp_path):
    """Each locked writer route advances its own (project, source) cursor and
    keeps the legacy bare cursor and earlier nights, including a budget-capped
    night that recorded no scores (#317, #322)."""
    from skillopt_sleep.__main__ import main
    from skillopt_sleep.config import load_config
    from skillopt_sleep.cycle import run_sleep_cycle

    proj = str(tmp_path / "proj")
    os.makedirs(proj)
    claude_home = str(tmp_path / ".claude")
    os.makedirs(os.path.join(claude_home, "projects"))
    source = "claude"
    cfg = load_config(
        invoked_project=proj, claude_home=claude_home, backend="mock",
        transcript_source=source,
    )
    legacy = "2026-01-01T00:00:00"
    budget_night = {"night": 1, "accepted": False, "n_tasks": 3, "staging": "s1"}
    seeded = SleepState(cfg.state_path)
    seeded.set_last_harvest(proj, legacy)
    seeded.begin_night()
    seeded.record_night(budget_night)
    seeded.save()

    def assert_kept():
        saved = SleepState.load(cfg.state_path)
        assert saved.data["last_harvest"][proj] == legacy
        assert saved.data["last_harvest"][harvest_cursor_key(proj, source)] > legacy
        assert saved.data["history"][0] == budget_night
        assert not list(Path(cfg.state_path).parent.glob(".sleep-state-*"))
        return saved

    run_sleep_cycle(cfg, dry_run=False)
    saved = assert_kept()
    assert saved.night == 2
    assert [row["night"] for row in saved.data["history"]] == [1, 2]

    # Clear the cycle's cursor so the handoff route must write its own.
    saved.data["last_harvest"].pop(harvest_cursor_key(proj, source))
    with SleepState.lock(cfg.state_path, timeout=0):
        saved.save()
    assert main([
        "run", "--backend", "handoff", "--project", proj,
        "--claude-home", claude_home, "--source", source,
    ]) == 0
    assert assert_kept().data["history"] == saved.data["history"]
