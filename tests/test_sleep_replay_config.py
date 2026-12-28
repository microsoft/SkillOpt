"""Offline tests for Codex time limits, retries and replay workers."""
import subprocess
import threading
from unittest.mock import Mock

import pytest

from skillopt_sleep import replay_config
from skillopt_sleep.backend import CodexCliBackend
from skillopt_sleep.replay import aggregate_scores, replay_batch, replay_one
from skillopt_sleep.types import TaskRecord


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    monkeypatch.setattr(replay_config, "ENV_FILE", path)
    for name in replay_config.KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("time.sleep", lambda _: None)
    return path


def task(name, split="val"):
    return TaskRecord(id=name, project="/project", intent=name, reference_kind="exact",
                      reference="yes", split=split)


def codex():
    return CodexCliBackend(codex_path="codex")


def ok(answer="yes"):
    return subprocess.CompletedProcess([], 0, stdout=answer, stderr="")


def test_dotenv_is_local_and_process_wins(settings, monkeypatch, tmp_path):
    assert codex().timeout == 240
    settings.write_text("export SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS='900' # seconds\n"
                        "SKILLOPT_SLEEP_WORKERS=2\nOTHER_VALUE=ignored\n", encoding="utf-8-sig")
    sub = tmp_path / "other"
    sub.mkdir()
    (sub / ".env").write_text("SKILLOPT_SLEEP_WORKERS=90")
    monkeypatch.chdir(sub)
    assert codex().timeout == 900
    assert replay_config.workers() == 2
    monkeypatch.setenv("SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS", "100")
    monkeypatch.setenv("SKILLOPT_SLEEP_WORKERS", "4")
    assert codex().timeout == 100
    assert replay_config.workers() == 4
    assert CodexCliBackend(codex_path="codex", timeout=12).timeout == 12


@pytest.mark.parametrize("setting", [
    "CODEX_TIMEOUT_SECONDS=0", "CODEX_TIMEOUT_ATTEMPTS=-1", "WORKERS=two",
])
def test_invalid_settings(settings, setting):
    settings.write_text("SKILLOPT_SLEEP_" + setting)
    with pytest.raises(ValueError, match="SKILLOPT_SLEEP_" + setting.split("=")[0]):
        codex()
        replay_config.workers()


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("attempts", [None, "", "2"])
def test_attempt_limit_preserves_normal_judging(settings, monkeypatch, tools, attempts):
    config = "SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS=5\n"
    if attempts is not None:
        config += f"SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS={attempts}\n"
    settings.write_text(config)
    run = Mock(side_effect=subprocess.TimeoutExpired("codex", 5))
    monkeypatch.setattr(subprocess, "run", run)
    t = task("slow")
    if tools:
        t.reference_kind = "rule"
        t.judge = {"checks": [{"op": "tool_called", "arg": "search"}]}
    backend = codex()
    result = replay_one(backend, t, "", "")
    expected = 2 if attempts else (1 if tools else 3)
    assert [c.kwargs["timeout"] for c in run.call_args_list] == [5] * expected
    assert "timed out" in backend.last_call_error
    assert result.response == ""
    assert result.hard == 0


def test_rubric_still_judges_empty_response_after_timeout(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1")
    run = Mock(side_effect=[subprocess.TimeoutExpired("codex", 5), ok('{"score":0.4}')])
    monkeypatch.setattr(subprocess, "run", run)
    t = task("rubric")
    t.reference_kind = "rubric"
    result = replay_one(codex(), t, "", "")
    assert result.response == ""
    assert (result.hard, result.soft) == (0, 0.4)
    assert run.call_count == 2


def test_parallel_timeout_is_local_and_cache_is_safe(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_WORKERS=2\n"
                        "SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1")
    barrier = threading.Barrier(2)

    def run(*args, **kwargs):
        barrier.wait(timeout=3)
        if "slow" in kwargs["input"]:
            raise subprocess.TimeoutExpired("codex", 5)
        return ok()

    monkeypatch.setattr(subprocess, "run", run)
    backend = codex()
    pairs = replay_batch(backend, [task("slow"), task("fast")], "", "")
    assert [r.hard for _, r in pairs] == [0, 1]
    assert aggregate_scores(pairs) == (0.5, 0.5)
    assert replay_one(backend, task("fast"), "", "").hard == 1


def test_timeout_retry_recovers_and_stops(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=2")
    run = Mock(side_effect=[subprocess.TimeoutExpired("codex", 5), ok()])
    monkeypatch.setattr(subprocess, "run", run)
    result = replay_one(codex(), task("retry"), "", "")
    assert result.hard == 1
    assert run.call_count == 2


def test_timeout_count_can_exceed_transient_limit(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=4")
    run = Mock(side_effect=subprocess.TimeoutExpired("codex", 1))
    monkeypatch.setattr(subprocess, "run", run)
    result = replay_one(codex(), task("timeout"), "", "")
    assert run.call_count == 4
    assert result.hard == result.soft == 0


def test_cli_rejects_invalid_workers_before_any_call(settings, monkeypatch, tmp_path, capsys):
    from skillopt_sleep import __main__, config

    monkeypatch.setattr(config, "HOME_STATE_DIR", str(tmp_path))
    settings.write_text("SKILLOPT_SLEEP_WORKERS=0")
    run = Mock(side_effect=AssertionError("must not invoke Codex"))
    monkeypatch.setattr(subprocess, "run", run)
    assert __main__.main(["run", "--backend", "codex", "--project", str(tmp_path)]) == 2
    assert "SKILLOPT_SLEEP_WORKERS" in capsys.readouterr().err
    run.assert_not_called()
