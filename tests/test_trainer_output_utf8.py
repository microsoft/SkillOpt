"""scripts/train.py prints UTF-8, so its output must be read as UTF-8.

For text pipes, Python uses the encoding of the locale. On Windows that is the
ANSI code page, and a Chinese or Korean one can't decode the dash in the
trainer's own messages. The WebUI then stopped reading, and the training hung
on a full pipe.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/Jürgen.yaml"
OUTPUT = f"BASELINE — evaluate initial skill on Selection set (valid_seen) --config {CONFIG}"

TRAINER = """
import sys

sys.stdout.reconfigure(encoding="utf-8")
print("BASELINE — evaluate initial skill on Selection set (valid_seen)", *sys.argv[1:])
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project with a stand-in trainer. Pipes use GBK by default, as on a Chinese Windows."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "train.py").write_text(TRAINER, encoding="utf-8")
    real_init = subprocess.Popen.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("encoding", "gbk")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", init)
    return tmp_path


def test_webui_reads_the_training_output(project, monkeypatch):
    fake_gradio = types.ModuleType("gradio")
    fake_gradio.themes = types.SimpleNamespace(Soft=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    from skillopt_webui import app

    monkeypatch.setattr(app, "PROJECT_ROOT", project)
    monkeypatch.setattr(app, "validate_training_config", lambda *args: None)
    manager = app.TrainingManager()
    threads = set(threading.enumerate())

    manager.start(CONFIG, {})
    for thread in set(threading.enumerate()) - threads:
        thread.join(30)

    assert manager.log_lines[1:] == [OUTPUT + "\n"]
    assert not manager.running


@pytest.fixture
def server():
    path = ROOT / "plugins" / "copilot" / "skillopt" / "mcp_server.py"
    spec = importlib.util.spec_from_file_location("skillopt_mcp_server_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mcp_tool_passes_arguments_and_output(server, project, monkeypatch, capsys):
    monkeypatch.setattr(server, "REPO_ROOT", str(project))
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "skillopt_train", "arguments": {"config": CONFIG}},
    }
    message = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(message), encoding="cp1252"))

    server.main()

    response = json.loads(capsys.readouterr().out)
    assert response["result"]["content"][0]["text"] == OUTPUT


def test_mcp_server_survives_an_invalid_byte(server, monkeypatch, capsys):
    ping = b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
    stdin = io.TextIOWrapper(io.BytesIO(b"\xe9{\n" + ping), encoding="utf-8", errors="surrogateescape")
    monkeypatch.setattr(sys, "stdin", stdin)

    server.main()

    assert json.loads(capsys.readouterr().out) == {"jsonrpc": "2.0", "id": 1, "result": {}}
