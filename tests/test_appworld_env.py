"""Offline tests for the AppWorld environment (no AppWorld server, no model calls)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillopt.envs.appworld import make_split
from skillopt.envs.appworld.adapter import AppWorldAdapter
from skillopt.envs.appworld.dataloader import AppWorldDataLoader
from skillopt.envs.appworld.episode import (
    REACT_PROMPT_PATH,
    SERVER_ENV_ALLOWLIST,
    initial_messages,
    load_app_descriptions,
)
from skillopt.envs.appworld.grading import grade_rollout
from skillopt.envs.appworld.rollout import (
    _conversation_for_reflection,
    _fail_reason,
    build_skill_suffix,
    run_batch,
)

SPLITS = Path(make_split.__file__).resolve().parent / "splits"


def _fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "appworld"
    lists = {
        "train": ["aaa1111_1", "aaa1111_2"],
        "dev": ["bbb2222_1"],
        "test_normal": ["ccc3333_1", "ccc3333_2"],
        "test_challenge": ["ddd4444_1"],
    }
    (root / "data" / "datasets").mkdir(parents=True)
    for name, ids in lists.items():
        (root / "data" / "datasets" / f"{name}.txt").write_text("\n".join(ids) + "\n")
        for task_id in ids:
            task = root / "data" / "tasks" / task_id
            task.mkdir(parents=True)
            (task / "specs.json").write_text(json.dumps({"instruction": f"do {task_id}"}))
    return root


def _episode(**kw) -> SimpleNamespace:
    base = dict(tgc=False, stop_reason="no_tool_call", task_completed=True,
                verifier_components={"failed_requirements": ["assert answers match."]},
                reward=0.5, verifier_status="ok", messages=[{}, {}], dispatches=[{}, {}])
    base.update(kw)
    return SimpleNamespace(**base)


# ── split construction and loading ──────────────────────────────────────────

def test_make_split_full_layout_is_deterministic(tmp_path: Path) -> None:
    root = _fake_root(tmp_path)
    counts = make_split.build(root, tmp_path / "a", "full")
    make_split.build(root, tmp_path / "b", "full")
    assert counts == {"train": 2, "val": 1, "test": 3}
    for split in ("train", "val", "test"):
        a = (tmp_path / "a" / split / "items.json").read_text()
        assert a == (tmp_path / "b" / split / "items.json").read_text()
    test = json.loads((tmp_path / "a" / "test" / "items.json").read_text())
    assert [t["source_split"] for t in test] == ["test_normal", "test_normal", "test_challenge"]
    assert test[0] == {"id": "ccc3333_1", "task_id": "ccc3333_1", "instruction": "do ccc3333_1",
                       "source_split": "test_normal", "scenario_id": "ccc3333", "task_type": "appworld"}


def test_make_split_rejects_a_task_in_two_splits(tmp_path: Path) -> None:
    root = _fake_root(tmp_path)
    (root / "data" / "datasets" / "dev.txt").write_text("aaa1111_1\n")
    with pytest.raises(SystemExit, match="in both"):
        make_split.build(root, tmp_path / "out", "full")


def test_make_split_rejects_unknown_test_set(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_split.build(_fake_root(tmp_path), tmp_path / "out", "rest")


def test_scen1_lists_hold_one_task_per_scenario() -> None:
    for name, size in (("test_normal_scen1", 56), ("test_challenge_scen1", 139)):
        ids = (SPLITS / f"{name}.txt").read_text().split()
        assert len(ids) == size == len(set(ids))
        scenarios = [i.rsplit("_", 1)[0] for i in ids]
        assert len(set(scenarios)) == size


def test_dataloader_reads_items_and_sets_task_description(tmp_path: Path) -> None:
    make_split.build(_fake_root(tmp_path), tmp_path / "split", "full")
    items = AppWorldDataLoader(split_dir=str(tmp_path / "split")).load_split_items(
        str(tmp_path / "split" / "train"))
    assert [i["task_description"] for i in items] == ["do aaa1111_1", "do aaa1111_2"]


def test_dataloader_names_make_split_when_items_are_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make_split"):
        AppWorldDataLoader(split_dir=str(tmp_path)).load_split_items(str(tmp_path / "train"))


# ── registration ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("module", ["scripts.train", "scripts.eval_only"])
def test_appworld_is_registered(module: str) -> None:
    mod = __import__(module, fromlist=["_register_builtins"])
    mod._register_builtins()
    assert mod._ENV_REGISTRY["appworld"] is AppWorldAdapter


# ── failure text and reflection conversation ────────────────────────────────

def test_checks_style_leads_with_the_failed_checks() -> None:
    text = _fail_reason(_episode(), "checks")
    assert text.startswith("Failed AppWorld checks: assert answers match.")
    assert "stop_reason" not in text
    assert "ended normally" in text


@pytest.mark.parametrize("stop, words", [("budget_exhausted", "tool-call budget"),
                                         ("truncated", "token limit"),
                                         ("context_overflow", "model context")])
def test_checks_style_names_a_stop_reason_that_explains_the_failure(stop: str, words: str) -> None:
    assert words in _fail_reason(_episode(stop_reason=stop, task_completed=False), "checks")


def test_checks_style_reports_a_missing_complete_task() -> None:
    text = _fail_reason(_episode(task_completed=False), "checks")
    assert "before apis.supervisor.complete_task succeeded" in text


def test_legacy_style_keeps_the_original_text() -> None:
    assert _fail_reason(_episode(task_completed=False), "legacy") == (
        "Episode ended with stop_reason=no_tool_call. "
        "apis.supervisor.complete_task was never called successfully. "
        "Failed AppWorld checks: assert answers match.")


def test_passed_task_has_no_failure_text() -> None:
    for style in ("checks", "legacy"):
        assert _fail_reason(_episode(tgc=True), style) == ""


def test_adapter_rejects_an_unknown_fail_reason_style() -> None:
    with pytest.raises(ValueError):
        AppWorldAdapter(fail_reason_style="verbose")


def test_conversation_pairs_tool_calls_with_their_results() -> None:
    call = {"id": "c1", "function": {"name": "execute_code", "arguments": json.dumps({"code": "print(1)"})}}
    episode = _episode(messages=[
        {"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
        {"role": "assistant", "content": "thinking", "tool_calls": [call]},
        {"role": "tool", "content": "1"},
        {"role": "assistant", "content": "Task complete."},
    ])
    result = {"stop_reason": "no_tool_call", "hard": 0, "soft": 0.5, "n_turns": 1,
              "fail_reason": _fail_reason(episode, "checks")}
    conv = _conversation_for_reflection({"instruction": "do it"}, episode, result, "checks")
    assert conv[0] == {"role": "user", "content": "Task: do it"}
    assert conv[1] == {"role": "assistant", "content": "thinking"}
    assert conv[2] == {"type": "tool_call", "cmd": "print(1)", "obs": "1"}
    assert conv[3] == {"role": "assistant", "content": "Task complete."}
    assert conv[-1]["role"] == "system" and conv[-1]["content"].startswith("Outcome: task_goal_completion=False")
    assert "stop_reason=" not in conv[-1]["content"]


# ── skill injection and rollout plumbing ────────────────────────────────────

def test_skill_suffix_is_empty_for_an_empty_skill() -> None:
    assert build_skill_suffix("") == build_skill_suffix("  \n") == ""
    assert build_skill_suffix("Rule A").endswith("Rule A\n")
    assert "## Skill Knowledge" in build_skill_suffix("Rule A")


def test_run_batch_rejects_an_unknown_fail_reason_style(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_batch(items=[], skill_content="", out_root=str(tmp_path), appworld_root="", appworld_venv="",
                  workers=1, port_base=0, port_span=1, max_steps=1, max_completion_tokens=1,
                  episode_token_wall=0, request_timeout=1, call_timeout=None, fail_reason_style="x")


def test_rollout_reuses_a_finished_batch_of_the_same_tasks(tmp_path: Path) -> None:
    rows = [{"id": "t1", "hard": 1}, {"id": "t2", "hard": 0}]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    adapter = AppWorldAdapter(appworld_venv="/nonexistent")
    got = adapter.rollout([{"id": "t2"}, {"id": "t1"}], "skill", str(tmp_path))
    assert got == rows


# ── grading and prompt ──────────────────────────────────────────────────────

def _audit(passes, failures, success):
    return {"appworld": {"tracker": {"passes": passes, "failures": failures, "success": success,
                                     "num_tests": len(passes) + len(failures)}}}


def test_grading_ignores_tests_a_do_nothing_agent_passes() -> None:
    free = {"requirement": "assert no model changes", "label": "no_op_pass"}
    earned = {"requirement": "assert song liked", "label": "no_op_fail"}
    missed = {"requirement": "assert answers match", "label": "no_op_fail"}
    out = grade_rollout(task_id="abc_1", audit_data=_audit([free, earned], [missed], False))
    assert (out.score, out.passed, out.status) == (0.5, False, "scored")
    assert out.components["failed_requirements"] == ["assert answers match"]
    nothing = grade_rollout(task_id="abc_1", audit_data=_audit([free], [earned, missed], False))
    assert nothing.score == 0.0
    assert grade_rollout(task_id="abc_1", audit_data=_audit([free, earned, missed], [], True)).passed is True


def test_grading_without_a_tracker_is_an_infrastructure_failure() -> None:
    out = grade_rollout(task_id="abc_1", audit_data=None)
    assert (out.score, out.passed, out.status) == (None, None, "grader_failure")


def test_initial_messages_fill_the_official_react_prompt() -> None:
    info = {"instruction": "Like my top song.", "datetime": "2023-05-18T12:00:00",
            "supervisor": {"first_name": "Ann", "last_name": "Lee", "email": "ann@x.com", "phone_number": "555"}}
    system, user = initial_messages(info, REACT_PROMPT_PATH.read_text(), budget=50, app_descriptions="[]")
    assert system["role"] == "system" and user["role"] == "user"
    assert user["content"].startswith("Like my top song.\n\n")
    assert "{{" not in user["content"] and "Ann" in user["content"]
    assert user["content"].endswith("You have at most 50 tool calls.")


def test_a_placeholder_with_no_value_raises() -> None:
    info = {"instruction": "x", "datetime": "d",
            "supervisor": {"first_name": "A", "last_name": "B", "email": "e", "phone_number": "p"}}
    with pytest.raises(ValueError, match="new_field"):
        initial_messages(info, "Hi {{ new_field }}", 50, app_descriptions="[]")


def test_initial_messages_fill_the_app_descriptions() -> None:
    info = {"instruction": "x", "datetime": "d",
            "supervisor": {"first_name": "A", "last_name": "B", "email": "e", "phone_number": "p"}}
    apps = json.dumps([{"name": "spotify", "description": "A music app."}], indent=1)
    _, user = initial_messages(info, REACT_PROMPT_PATH.read_text(), 50, app_descriptions=apps)
    assert "{{" not in user["content"]
    assert 'Output:\n```\n[\n {\n  "name": "spotify"' in user["content"]


def _fake_venv(tmp_path: Path, stdout: str, rc: int = 0) -> Path:
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text(f"#!/bin/sh\ncat <<'EOF'\n{stdout}\nEOF\nexit {rc}\n")
    (bin_dir / "python").chmod(0o755)
    return tmp_path / "venv"


def test_load_app_descriptions_reads_the_appworld_venv(tmp_path: Path) -> None:
    text = json.dumps([{"name": "venmo", "description": "Pay people."}], indent=1)
    assert load_app_descriptions(_fake_venv(tmp_path, text)) == text


@pytest.mark.parametrize("stdout, rc", [("[]", 0), ("oops", 1)])
def test_load_app_descriptions_fails_loudly(tmp_path: Path, stdout: str, rc: int) -> None:
    with pytest.raises((RuntimeError, ValueError)):
        load_app_descriptions(_fake_venv(tmp_path, stdout, rc))



# ── Server contract: a fake AppWorld venv whose ``bin/python`` serves the environment routes ──

_FAKE_PYTHON = r'''#!{python}
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
RECORDS = HOME / "records"
RECORDS.mkdir(exist_ok=True)
MODE = (HOME / "mode").read_text().strip() if (HOME / "mode").exists() else "ok"

if sys.argv[1:2] == ["-c"]:
    print(json.dumps([{{"name": "spotify", "description": "A music app."}}], indent=1))
    sys.exit(0)

args = sys.argv[1:]
host, port = args[args.index("--host") + 1], int(args[args.index("--port") + 1])
(RECORDS / f"server-{{os.getpid()}}.json").write_text(json.dumps({{"argv": args, "env": dict(os.environ)}}))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _reply(self, code, output):
        body = json.dumps({{"output": output}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply(200, "AppWorld")

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{{}}")
        with (RECORDS / "requests.jsonl").open("a") as f:
            f.write(json.dumps({{"pid": os.getpid(), "route": self.path, "payload": payload}}) + "\n")
        if self.path == "/initialize":
            if MODE == "broken":
                return self._reply(500, None)
            return self._reply(200, {{"task_id": payload["task_id"], "instruction": "do it", "datetime": "now",
                                     "supervisor": {{"first_name": "A", "last_name": "B", "email": "e",
                                                    "phone_number": "p"}}}})
        if self.path == "/execute":
            return self._reply(200, "ok")
        if self.path == "/task_completed":
            return self._reply(200, True)
        if self.path == "/evaluate":
            return self._reply(200, {{"success": True, "num_tests": 1, "difficulty": 1, "failures": [],
                                     "passes": [{{"requirement": "r", "label": "no_op_fail"}}]}})
        return self._reply(200, None)


ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


def _serving_venv(tmp_path: Path, mode: str = "ok") -> Path:
    import sys

    venv = tmp_path / "aw_venv"
    (venv / "bin").mkdir(parents=True)
    python = venv / "bin" / "python"
    python.write_text(_FAKE_PYTHON.format(python=sys.executable))
    python.chmod(0o755)
    (venv / "mode").write_text(mode)
    return venv


def _records(venv: Path) -> tuple[list[dict], list[dict]]:
    records = venv / "records"
    servers = [json.loads(p.read_text()) | {"pid": int(p.stem.split("-")[1])} for p in records.glob("server-*.json")]
    lines = (records / "requests.jsonl").read_text().splitlines() if (records / "requests.jsonl").exists() else []
    return servers, [json.loads(line) for line in lines]


def _free_port_base() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _scripted_target(**_: object):
    """Call execute_code once, then answer without a tool call."""
    messages = _["messages"]
    if any(m.get("role") == "tool" for m in messages):
        return {"content": "done", "metadata": {"finish_reason": "stop"}}, {"completion_tokens": 1}
    call = {"id": "c1", "function": {"name": "execute_code",
                                     "arguments": json.dumps({"code": "apis.supervisor.complete_task()"})}}
    return {"content": "", "tool_calls": [call], "metadata": {"finish_reason": "tool_calls"}}, {"completion_tokens": 3}


def _batch(tmp_path: Path, venv: Path, n_tasks: int, workers: int) -> list[dict]:
    root = _fake_root(tmp_path)
    items = [{"id": f"t{i}", "task_id": f"aaa1111_{i}", "instruction": "do it"} for i in range(n_tasks)]
    return run_batch(items=items, skill_content="", out_root=str(tmp_path / "out"), appworld_root=str(root),
                     appworld_venv=str(venv), workers=workers, port_base=_free_port_base(), port_span=40,
                     max_steps=50, max_completion_tokens=64, episode_token_wall=0, request_timeout=30,
                     call_timeout=None)


def _alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}").exists() and "zombie" not in Path(f"/proc/{pid}/status").read_text()


@pytest.fixture
def server_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from skillopt.envs.appworld import rollout

    monkeypatch.setattr(rollout, "PORT_LOCK_DIR", tmp_path / "locks")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)  # so only the code's own bypass can save it
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("FAKE_PROVIDER_API_KEY", "sk-secret")
    return rollout


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="uses /proc to check server processes")
def test_run_batch_server_contract(tmp_path: Path, server_sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_sandbox, "chat_target_messages", _scripted_target)
    venv = _serving_venv(tmp_path)
    results = _batch(tmp_path, venv, n_tasks=3, workers=2)

    assert [r["hard"] for r in results] == [1, 1, 1]  # requests reached the servers despite http_proxy
    servers, requests = _records(venv)
    assert servers
    for server in servers:
        argv, env = server["argv"], server["env"]
        assert argv[:2] == ["-m", "uvicorn"] and "appworld.serve.environment:app" in argv
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert "FAKE_PROVIDER_API_KEY" not in env and "http_proxy" not in env and "HTTP_PROXY" not in env
        assert set(env) - {"APPWORLD_ROOT", "APPWORLD_CACHE", "NO_PROXY", "no_proxy"} <= set(
            SERVER_ENV_ALLOWLIST) | {k for k in env if k.startswith("LC_")}
        assert not _alive(server["pid"]), "server left running after run_batch"
    inits = [r["payload"] for r in requests if r["route"] == "/initialize"]
    assert len(inits) == 3 and all(p["load_ground_truth"] is False for p in inits)
    closes = [r["payload"]["task_id"] for r in requests if r["route"] == "/close"]
    assert sorted(closes) == sorted(p["task_id"] for p in inits)  # one world per task
    assert all(p.read_text() == "" for p in (tmp_path / "locks").glob("*.lock"))  # ports released


class _Abort(BaseException):
    pass


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="uses /proc to check server processes")
def test_run_batch_cancels_queued_tasks_on_error(tmp_path: Path, server_sandbox,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def _explode(**_: object):
        raise _Abort("stop")

    monkeypatch.setattr(server_sandbox, "chat_target_messages", _explode)
    venv = _serving_venv(tmp_path)
    with pytest.raises(_Abort):
        _batch(tmp_path, venv, n_tasks=8, workers=1)
    servers, requests = _records(venv)
    assert len([r for r in requests if r["route"] == "/initialize"]) <= 2  # the queued tasks never ran
    assert all(not _alive(s["pid"]) for s in servers)


def test_run_batch_aborts_when_every_task_is_an_infrastructure_failure(
        tmp_path: Path, server_sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_sandbox, "chat_target_messages", _scripted_target)
    with pytest.raises(RuntimeError, match="infrastructure failures"):
        _batch(tmp_path, _serving_venv(tmp_path, mode="broken"), n_tasks=2, workers=1)


def test_run_batch_needs_an_appworld_venv(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="APPWORLD_VENV"):
        run_batch(items=[{"id": "t", "task_id": "x"}], skill_content="", out_root=str(tmp_path / "o"),
                  appworld_root=str(tmp_path), appworld_venv="", workers=1, port_base=1, port_span=1,
                  max_steps=1, max_completion_tokens=1, episode_token_wall=0, request_timeout=1,
                  call_timeout=None)


def test_a_port_lock_excludes_a_second_claim(tmp_path: Path, server_sandbox) -> None:
    port = _free_port_base()
    first = server_sandbox._try_claim(port)
    assert first is not None
    assert server_sandbox._try_claim(port) is None  # what a second run sharing the range sees
    first.release()
    second = server_sandbox._try_claim(port)
    assert second is not None
    second.release()


def test_pool_acquire_raises_once_no_server_can_be_started(tmp_path: Path) -> None:
    import queue
    import threading

    from skillopt.envs.appworld.rollout import ServerPool

    class _Server:
        port, dead, needs_restart, proc = 1, False, False, None

        def stop(self) -> None:
            pass

    pool = ServerPool.__new__(ServerPool)
    pool.idle, pool.busy, pool.claims, pool.closed = queue.Queue(), set(), {}, False
    pool._lock, pool.capacity, pool.log_dir = threading.Lock(), 1, tmp_path

    def _fail() -> None:
        raise RuntimeError("cannot start")

    pool._new_server = _fail
    server = _Server()
    pool.idle.put(server)
    pool.release(pool.acquire(), healthy=False)  # its replacement fails to start
    assert pool.capacity == 0
    with pytest.raises(RuntimeError, match="no AppWorld server left"):
        pool.acquire()


def test_stop_tolerates_a_server_that_already_exited(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from skillopt.envs.appworld.episode import AppWorldServer

    server = AppWorldServer(1, Path("."), Path("."), Path("log"))
    server.proc = SimpleNamespace(pid=999999, poll=lambda: None)

    def _gone(*_: object) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", _gone)
    server.stop()


def test_sigterm_becomes_system_exit_during_a_batch() -> None:
    import os
    import signal

    from skillopt.envs.appworld.rollout import _sigterm_as_exit

    with pytest.raises(SystemExit), _sigterm_as_exit():
        os.kill(os.getpid(), signal.SIGTERM)
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_unknown_tools_are_refused_not_executed() -> None:
    from skillopt.envs.appworld.episode import ChatModel, run_episode

    class _Server:
        root, needs_restart = Path("/nonexistent"), False

        def __init__(self) -> None:
            self.routes: list[tuple[str, dict]] = []

        def post(self, route: str, payload: dict) -> object:
            self.routes.append((route, payload))
            if route == "/initialize":
                return {"instruction": "x", "datetime": "d", "supervisor": {
                    "first_name": "A", "last_name": "B", "email": "e", "phone_number": "p"}}
            if route == "/evaluate":
                return {"success": False, "num_tests": 1, "passes": [], "failures": [{"requirement": "r"}]}
            return None

    class _Chat(ChatModel):
        calls = 0

        def complete(self, messages, tools, max_tokens):
            self.calls += 1
            if self.calls == 1:
                return {"tool_calls": [{"id": "c", "function": {"name": "print", "arguments": "{}"}}]}, {}
            return {"content": "done"}, {}

    server = _Server()
    episode = run_episode(_Chat(), server, "aaa1111_1", "exp", template="{{ instruction }}", app_descriptions="[]")
    assert [route for route, _ in server.routes] == ["/initialize", "/task_completed", "/evaluate", "/close"]
    assert episode.dispatches == []
    assert "unknown tool" in episode.messages[3]["content"]
