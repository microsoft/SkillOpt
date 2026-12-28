"""Offline tests for Codex replay settings and paired timeout handling."""
import subprocess
import threading
from unittest.mock import Mock

import pytest

from skillopt_sleep import replay_config
from skillopt_sleep.backend import CodexCliBackend
from skillopt_sleep.consolidate import consolidate
from skillopt_sleep.replay import aggregate_scores, replay_batch, replay_one
from skillopt_sleep.types import EditRecord, TaskRecord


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
    "TIMEOUT_SCORE=nan", "TIMEOUT_SCORE=1.5", "TIMEOUT_SCORE=-1",
])
def test_invalid_settings(settings, setting):
    settings.write_text("SKILLOPT_SLEEP_" + setting)
    with pytest.raises(ValueError, match="SKILLOPT_SLEEP_" + setting.split("=")[0]):
        codex()
        replay_config.workers()


@pytest.mark.parametrize("tools", [False, True])
def test_attempt_limit_excludes_timeouts_without_judging(settings, monkeypatch, tools):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=2\n"
                        "SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS=5\n"
                        "SKILLOPT_SLEEP_TIMEOUT_SCORE=exclude\n")
    run = Mock(side_effect=subprocess.TimeoutExpired("codex", 5))
    monkeypatch.setattr(subprocess, "run", run)
    t = task("slow")
    t.reference_kind = "rubric"
    if tools:
        t.reference_kind = "rule"
        t.judge = {"checks": [{"op": "tool_called", "arg": "search"}]}
    result = replay_one(codex(), t, "", "")
    assert [c.kwargs["timeout"] for c in run.call_args_list] == [5, 5]
    assert result.timeout_excluded
    assert "timed out" in result.fail_reason


def test_judge_timeout_can_be_scored(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1\nSKILLOPT_SLEEP_TIMEOUT_SCORE=0.25")
    run = Mock(side_effect=[ok(), subprocess.TimeoutExpired("codex", 5)])
    monkeypatch.setattr(subprocess, "run", run)
    t = task("rubric")
    t.reference_kind = "rubric"
    result = replay_one(codex(), t, "", "")
    assert not result.timeout_excluded
    assert (result.hard, result.soft) == (0.25, 0.25)
    assert run.call_count == 2


def test_parallel_timeout_is_local_and_cache_is_safe(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_WORKERS=2\nSKILLOPT_SLEEP_TIMEOUT_SCORE=exclude\n"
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
    assert [r.timeout_excluded for _, r in pairs] == [True, False]
    assert aggregate_scores(pairs) == (1, 1)
    assert replay_one(backend, task("fast"), "", "").hard == 1


def test_timeout_retry_recovers_and_stops(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=2\nSKILLOPT_SLEEP_TIMEOUT_SCORE=exclude")
    run = Mock(side_effect=[subprocess.TimeoutExpired("codex", 5), ok()])
    monkeypatch.setattr(subprocess, "run", run)
    result = replay_one(codex(), task("retry"), "", "")
    assert result.hard == 1 and not result.timeout_excluded
    assert run.call_count == 2


@pytest.mark.parametrize("timeout_on", ["old", "new", "both"])
def test_gate_pairs_exclusions_and_filters_training(settings, monkeypatch, timeout_on):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1\n"
                        "SKILLOPT_SLEEP_TIMEOUT_SCORE=exclude\n")
    backend = codex()

    def run(*args, **kwargs):
        prompt = kwargs["input"]
        candidate = "new-guidance" in prompt
        if "slow" in prompt and (timeout_on == "both" or candidate == (timeout_on == "new")):
            raise subprocess.TimeoutExpired("codex", 10)
        if "unavailable" in prompt:
            raise subprocess.TimeoutExpired("codex", 10)
        return ok("yes" if candidate or "slow" in prompt else "no")

    monkeypatch.setattr(subprocess, "run", run)
    backend.reflect = Mock(return_value=[EditRecord("skill", "add", "new-guidance")])
    result = consolidate(backend, [task("unavailable", "train"), task("normal", "train"),
                                   task("slow"), task("common")], "", "",
                         evolve_memory=False, gate_no_regression=True, gate_metric="hard")
    assert result.accepted
    assert (result.baseline_score, result.candidate_score) == (0, 1)
    assert [t.id for t, _ in backend.reflect.call_args.args[0]] == ["normal"]
    for trial in result.gate_trials:
        assert trial["task_deltas"][0]["status"] == "excluded_timeout"
        assert not trial["blocked_by_regression"]


def test_no_comparable_tasks_cannot_pass(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1\nSKILLOPT_SLEEP_TIMEOUT_SCORE=exclude")
    backend = codex()

    def run(*args, **kwargs):
        if "new-guidance" in kwargs["input"]:
            return ok()
        raise subprocess.TimeoutExpired("codex", 10)

    monkeypatch.setattr(subprocess, "run", run)
    backend.reflect = Mock(return_value=[EditRecord("skill", "add", "new-guidance")])
    result = consolidate(backend, [task("train", "train"), task("slow")], "", "", evolve_memory=False)
    assert not result.accepted
    assert not result.gate_trials[0]["accepted"]
    assert result.gate_trials[0]["baseline_score"] is None
    assert result.gate_trials[0]["candidate_score"] is None


def test_timeout_count_can_exceed_transient_limit(settings, monkeypatch):
    settings.write_text("SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=4")
    run = Mock(side_effect=subprocess.TimeoutExpired("codex", 1))
    monkeypatch.setattr(subprocess, "run", run)
    result = replay_one(codex(), task("timeout"), "", "")
    assert run.call_count == 4
    assert result.hard == result.soft == 0
    assert not result.timeout_excluded


@pytest.mark.parametrize("policy", ["exclude", "0"])
def test_all_timeout_report_and_no_extra_retry(settings, monkeypatch, tmp_path, policy):
    from skillopt_sleep.__main__ import _report_payload
    from skillopt_sleep.config import SleepConfig
    from skillopt_sleep.cycle import run_sleep_cycle

    settings.write_text(f"SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS=1\nSKILLOPT_SLEEP_TIMEOUT_SCORE={policy}")
    cfg = SleepConfig()
    cfg.data.update(invoked_project=str(tmp_path), state_dir=str(tmp_path / "state"),
                    backend="codex", evolve_memory=False)
    backend = codex()
    backend.reflect = Mock(return_value=[])
    run = Mock(side_effect=subprocess.TimeoutExpired("codex", 1))
    monkeypatch.setattr(subprocess, "run", run)
    outcome = run_sleep_cycle(cfg, seed_tasks=[task("train", "train"), task("validation")],
                              dry_run=True, backend=backend)
    assert run.call_count == 2
    payload = _report_payload(outcome.report, outcome)
    if policy == "exclude":
        assert payload["gate_action"] == "no_validation_scores"
        assert payload["baseline"] is payload["candidate"] is None
    else:
        assert payload["baseline"] == payload["candidate"] == 0
    assert not payload["accepted"]


def test_cli_rejects_invalid_workers_before_any_call(settings, monkeypatch, tmp_path, capsys):
    from skillopt_sleep import __main__, config

    monkeypatch.setattr(config, "HOME_STATE_DIR", str(tmp_path))
    settings.write_text("SKILLOPT_SLEEP_WORKERS=0")
    run = Mock(side_effect=AssertionError("must not invoke Codex"))
    monkeypatch.setattr(subprocess, "run", run)
    assert __main__.main(["run", "--backend", "codex", "--project", str(tmp_path)]) == 2
    assert "SKILLOPT_SLEEP_WORKERS" in capsys.readouterr().err
    run.assert_not_called()
