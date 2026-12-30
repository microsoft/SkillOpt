# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from skillopt.envs.dokimi.runner import _image_id, run_dokimi

HEADER = b"---\r\nname: my-skill\r\ndescription: example\r\n---\r\n\r\n"
BODY = "Try [local resource](references/ref.md).\n"


@pytest.fixture()
def kwargs(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "references").mkdir()
    (seed / "references/ref.md").write_bytes(b"resource")
    (seed / "SKILL.md").write_bytes(HEADER + b"old body\n")
    cli = tmp_path / "Dokimi checkout" / "cli.py"
    schemas = cli.parent / "dokimi/schemas"
    schemas.mkdir(parents=True)
    schema = {"properties": {"results": {"items": {"properties": {"output_dir": {"type": "string"}}}}}}
    (schemas / "task_runs.v1.json").write_text(json.dumps(schema))
    cli.write_text(
        """import json, os, sys
from pathlib import Path
assert Path.cwd() == Path(__file__).parent
assert 'OPENAI_COMPATIBLE_API_KEY' not in os.environ
assert 'OPTIMIZER_OPENAI_COMPATIBLE_API_KEY' not in os.environ
assert 'PYTHONPATH' not in os.environ
assert os.environ.get('AWS_REGION') == 'us-west-2'
image = {'source': 'docker_image', 'ref': 'demo', 'id': 'sha256:' + '0' * 64}
artifact = {'results': [{'task': 'a', 'repeat': 1, 'elapsed_sec': 2, 'metrics': {'image': image}}]}
Path(sys.argv[sys.argv.index('--out') + 1]).write_text(json.dumps(artifact))
""", encoding="utf-8")
    return dict(python=Path(sys.executable), cli=cli, tasks_root=tmp_path / "tasks", skill_bundle=seed,
                skill_content=BODY, out_dir=tmp_path / "rollout output", task_ids=["a", "b"],
                model="test-target", reps=2, timeout_sec=3, phase="eval", splits=["val", "test"],
                optimizer_model="test-optimizer")


def test_external_runner_and_resource_snapshot(kwargs, monkeypatch):
    for name in ("OPENAI_COMPATIBLE_API_KEY", "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY", "PYTHONPATH"):
        monkeypatch.setenv(name, "never-pass-to-target")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    seed = kwargs["skill_bundle"]
    (seed / "relative-link").symlink_to("references/ref.md")

    artifact, harness, run = run_dokimi(**kwargs)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["command"] == [
        str(Path(sys.executable).absolute()), str(kwargs["cli"]), "tasks", "run",
        "--tasks-root", str(kwargs["tasks_root"]), "--tasks", "a,b", "--harness", harness, "--model", "test-target",
        "--reps", "2", "--out-dir", str(run / "trials"), "--out", str(run / "tasks.json"),
        "--out-md", str(run / "tasks.md"),
    ]
    assert harness == f"docker-claude-skill:{run / 'skill'}"
    assert json.loads((run / "tasks.json").read_text()) == artifact
    assert (run / "skill" / "SKILL.md").read_bytes() == HEADER + BODY.encode()
    assert (run / "skill" / "references/ref.md").read_bytes() == b"resource"
    assert (run / "skill" / "relative-link").readlink() == Path("references/ref.md")
    assert (seed / "SKILL.md").read_bytes() == HEADER + b"old body\n"
    assert manifest["seed_bundle_sha256"] == manifest["seed_bundle_sha256_after"]
    assert manifest["candidate_bundle_sha256"] != manifest["seed_bundle_sha256"]
    assert manifest["body_sha256"] == hashlib.sha256(BODY.encode()).hexdigest()
    assert manifest["measurements"][0]["image_id"] == "sha256:" + "0" * 64
    assert manifest["measurements"][0]["elapsed_sec"] == 2
    assert manifest["measurements"][0]["cost_usd"] is None
    assert "never-pass-to-target" not in (run / "manifest.json").read_text()
    _, _, second = run_dokimi(**kwargs)
    assert second != run
    assert json.loads((second / "manifest.json").read_text())["candidate_bundle_sha256"] == manifest["candidate_bundle_sha256"]


def test_invalid_schema_preserves_raw_diagnostic_before_measurements(kwargs, monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    cli = kwargs["cli"]
    cli.write_text(cli.read_text().replace("'repeat': 1", "'repeat': 1, 'output_dir': 42"))
    with pytest.raises(RuntimeError, match="Invalid task_runs.v1") as exc:
        run_dokimi(**kwargs)
    raw, = kwargs["out_dir"].glob("*/tasks.json")
    assert str(raw) in str(exc.value)
    assert json.loads(raw.read_text())["results"][0]["output_dir"] == 42


@pytest.mark.parametrize("failure", ["timeout", "exit", "malformed", "no output", "missing executable"])
def test_runner_fails_and_preserves_diagnostics(kwargs, failure):
    script = "import sys, time\nfrom pathlib import Path\n"
    raw = "Path(sys.argv[sys.argv.index('--out') + 1]).write_text('partial')\n"
    if failure == "timeout":
        kwargs["timeout_sec"] = 0.4
        script += raw + "time.sleep(60)\n"
    elif failure == "exit":
        script += raw + "sys.exit(3)\n"
    elif failure == "malformed":
        script += raw
    elif failure == "missing executable":
        kwargs["python"] = kwargs["cli"].parent / "missing"
    kwargs["cli"].write_text(script)
    with pytest.raises(RuntimeError, match="Dokimi batch failed") as exc:
        run_dokimi(**kwargs)
    run, = kwargs["out_dir"].iterdir()
    assert str(run / "dokimi.log") in str(exc.value)
    assert (run / "manifest.json").is_file()
    assert (run / "dokimi.log").is_file()
    if failure == "timeout":
        assert isinstance(exc.value.__cause__, subprocess.TimeoutExpired)
    # A deadline can expire before the child has opened its output.
    if failure in {"exit", "malformed"}:
        assert (run / "tasks.json").read_text() == "partial"


def test_refuse_escape_via_resource_link(kwargs):
    (kwargs["skill_bundle"] / "private").symlink_to(kwargs["cli"])
    with pytest.raises(ValueError, match="outside the bundle"):
        run_dokimi(**kwargs)


def test_inspect_built_image(monkeypatch):
    def inspect(command, **kwargs):
        assert command == ["docker", "image", "inspect", "--format", "{{.Id}}", "--", "dokimi/demo:latest"]
        return subprocess.CompletedProcess(command, 0, "sha256:" + "1" * 64 + "\n")

    monkeypatch.setattr(subprocess, "run", inspect)
    assert _image_id({"source": "build", "ref": "dokimi/demo:latest"}, {}) == "sha256:" + "1" * 64


def test_task_selection_confined_even_if_cli_has_same_name(kwargs):
    (kwargs["cli"].parent / "a").mkdir()
    kwargs["tasks_root"].mkdir()
    kwargs["cli"].write_text("""import json, sys
from pathlib import Path
assert Path.cwd() == Path(sys.argv[sys.argv.index('--tasks-root') + 1])
Path(sys.argv[sys.argv.index('--out') + 1]).write_text(json.dumps({'results': []}))
""")
    _, _, run = run_dokimi(**kwargs)
    assert json.loads((run / "manifest.json").read_text())["cwd"] == str(kwargs["tasks_root"])


@pytest.mark.parametrize("forward", [True, False])
def test_aws_child_environment(kwargs, monkeypatch, forward, caplog):
    names = "AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE AWS_CONFIG_FILE AWS_SHARED_CREDENTIALS_FILE".split()
    for name in names + ["AWS_BEARER_TOKEN_BEDROCK"]:
        monkeypatch.setenv(name, "test-placeholder")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    cli = kwargs["cli"]
    cli.write_text(cli.read_text() + f"""
assert os.environ["AWS_BEARER_TOKEN_BEDROCK"] == "test-placeholder"
assert all((k in os.environ) == {forward} for k in {names})
assert not list(Path(os.environ["CLAUDE_CONFIG_DIR"]).iterdir())
""")
    if forward:
        kwargs["forward_aws_credentials"] = True
    run_dokimi(**kwargs)
    assert ("AWS credentials" in caplog.text) == forward
    assert "test-placeholder" not in caplog.text


def test_timeout_stops_child_group(kwargs):
    kwargs["cli"].write_text("""
import subprocess, sys, time
import tempfile
from pathlib import Path
Path("scratch").write_text(tempfile.gettempdir())
Path(tempfile.gettempdir(), "dummy-credential").touch()
subprocess.Popen([sys.executable, '-c', '''
import signal, time
from pathlib import Path
def stop(*args):
    Path("stopped").touch()
    raise SystemExit
signal.signal(signal.SIGTERM, stop)
time.sleep(6)
'''])
time.sleep(6)
""")
    kwargs["timeout_sec"] = 1
    with pytest.raises(RuntimeError, match="batch failed"):
        run_dokimi(**kwargs)
    assert (kwargs["cli"].parent / "stopped").exists()
    scratch = Path((kwargs["cli"].parent / "scratch").read_text())
    assert not (scratch / "dummy-credential").exists()


def test_cleanup_scoped_to_new_task_networks(monkeypatch):
    from skillopt.envs.dokimi import supervisor

    old = "dokimi-run-a-23-123456"
    label = "dokimi-run-a-23-abcdef"
    calls = []

    def docker(*args):
        calls.append(args)
        return "abc123" if args[0] == "ps" else ""

    monkeypatch.setattr(supervisor, "_docker", docker)
    monkeypatch.setattr(supervisor, "_networks", lambda: {
        old, label, "dokimi-run-a-24-abcdef", "dokimi-run-b-23-abcdef", "dokimi-run-a-23-unknown",
    })
    supervisor._cleanup(23, ["a"], {old})
    assert calls == [
        ("ps", "-aq", "--filter", f"label=dokimi.run={label}"),
        ("rm", "-f", "abc123"),
        ("network", "rm", f"dokimi-net-{label}"),
    ]


def test_manifest_counts_agent_deadlines(kwargs, monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    cli = kwargs["cli"]
    cli.write_text(cli.read_text().replace("'image': image", "'image': image, 'solver_timeout': 'killed after 2s, no result event'"))
    _, _, run = run_dokimi(**kwargs)
    assert json.loads((run / "manifest.json").read_text())["solver_timeouts"] == 1
