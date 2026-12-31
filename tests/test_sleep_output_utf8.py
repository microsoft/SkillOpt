"""SkillOpt-Sleep's commands and MCP servers exchange UTF-8 through pipes.

On Windows, Python uses the ANSI code page for pipes by default. The tests set
code page 1252 for them, so they show the same behavior on every system.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from skillopt_sleep.staging import write_staging
from skillopt_sleep.types import SleepReport

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project with a staged night, and a home directory of its own."""
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    real_init = subprocess.Popen.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("encoding", "cp1252")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", init)

    path = tmp_path / "Jürgen"
    path.mkdir()
    write_staging(
        str(path),
        report=SleepReport(night=1, project=str(path), accepted=False),
        proposed_skill=None,
        proposed_memory=None,
        live_skill_path="",
        live_memory_path="",
        report_md="### `final` candidate — rejected (0.000 → 0.000)\n",
    )
    return path


def test_status_prints_the_report_to_a_pipe(project):
    result = subprocess.run(
        [sys.executable, "-m", "skillopt_sleep", "status", "--project", str(project)],
        cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert f"[sleep] project: {project}\n" in result.stdout
    assert "candidate — rejected (0.000 → 0.000)" in result.stdout


@pytest.fixture(params=["copilot", "devin"])
def server(request, monkeypatch):
    path = ROOT / "plugins" / request.param / "mcp_server.py"
    spec = importlib.util.spec_from_file_location(f"{request.param}_mcp_server_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_mcp_server_passes_the_project_and_the_report(server, project, monkeypatch, capsys):
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "sleep_status", "arguments": {"project": str(project)}},
    }
    message = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(message), encoding="cp1252"))

    server.main()

    result = json.loads(capsys.readouterr().out)["result"]
    text = result["content"][0]["text"]
    assert not result["isError"], text
    assert f"[sleep] project: {project}\n" in text
    assert "candidate — rejected (0.000 → 0.000)" in text


def test_mcp_server_survives_an_invalid_byte(server, monkeypatch, capsys):
    ping = b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
    stdin = io.TextIOWrapper(io.BytesIO(b"\xe9{\n" + ping), encoding="utf-8", errors="surrogateescape")
    monkeypatch.setattr(sys, "stdin", stdin)

    server.main()

    error, pong = map(json.loads, capsys.readouterr().out.splitlines())
    assert error["error"]["message"] == "parse error"
    assert pong == {"jsonrpc": "2.0", "id": 1, "result": {}}
