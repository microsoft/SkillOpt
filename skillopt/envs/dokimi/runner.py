# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Package the skill and run the separately installed Dokimi CLI."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .results import PINNED_COMMIT, cell_repeat, validate_schema

# The supported target is Claude Code in a Dokimi container on Bedrock.
# Never forward an optimizer key, arbitrary Python import path or plugin setting.
_CHILD_ENV = set("""
    PATH HOME LANG TMPDIR DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG DOCKER_TLS_VERIFY DOCKER_CERT_PATH
    HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy
    SSL_CERT_FILE NODE_EXTRA_CA_CERTS REQUESTS_CA_BUNDLE AWS_CA_BUNDLE
    AWS_REGION AWS_DEFAULT_REGION AWS_BEARER_TOKEN_BEDROCK
    AWS_ENDPOINT_URL_BEDROCK_RUNTIME CLAUDE_CODE_USE_BEDROCK ANTHROPIC_BEDROCK_BASE_URL DOKIMI_PROXY_IMAGE
    LITELLM_LOCAL_MODEL_COST_MAP
""".split())
_AWS_CREDENTIALS = {
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
    "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE",
}
_LOG = logging.getLogger(__name__)
LOADING_HARNESSES = {"forced": "docker-claude-skill", "discovery": "docker-claude-skill-discover"}
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_FRONTMATTER = re.compile(rb"\A---[ \t]*\r?\n.*?^---[ \t]*\r?\n(?:[ \t]*\r?\n)*", re.MULTILINE | re.DOTALL)


def _bundle_hash(root: Path) -> str:
    """Hash relative names and file bytes, including the destinations of relative links."""
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            target = path.readlink()
            if target.is_absolute() or not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"Skill resource links outside the bundle: {path}")
            value = ["link", str(target)]
        elif path.is_file():
            value = ["file", hashlib.sha256(path.read_bytes()).hexdigest()]
        elif path.is_dir():
            value = ["dir"]
        else:
            raise ValueError(f"Unsupported skill resource: {path}")
        entries.append([path.relative_to(root).as_posix(), *value])
    return hashlib.sha256(json.dumps(entries, ensure_ascii=False).encode()).hexdigest()


def _revision(directory: Path) -> str | None:
    try:
        proc = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=directory, capture_output=True,
                              text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _image_id(image: dict, env: dict[str, str]) -> str | None:
    if image.get("source") == "docker_image" and _IMAGE_ID.fullmatch(str(image.get("id"))):
        return image["id"]
    if image.get("source") != "build" or not isinstance(image.get("ref"), str):
        return None
    # Built images are tagged by task. BuildKit's quiet build output can be a
    # manifest digest which cannot subsequently be used to start the container.
    proc = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", "--", image["ref"]],
                          env=env, capture_output=True, text=True, timeout=30, check=True)
    image_id = proc.stdout.strip()
    if not _IMAGE_ID.fullmatch(image_id):
        raise ValueError(f"Docker returned an invalid image ID for {image['ref']!r}")
    return image_id


def _measurements(artifact: dict, env: dict[str, str]) -> list[dict]:
    measurements = []
    images = {}
    for row in artifact.get("results", []):
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            continue
        metrics = row["metrics"]
        image = metrics.get("image")
        if not isinstance(image, dict):
            image = {}
        key = tuple(str(image.get(k)) for k in ("source", "ref", "id"))
        if key not in images:
            images[key] = _image_id(image, env)
        measurements.append({
            "task": row.get("task"), "repeat": cell_repeat(row), "image_id": images[key],
            "elapsed_sec": row.get("elapsed_sec"), "cost_usd": metrics.get("cost_usd"),
            "n_calls": metrics.get("n_calls"), "cost_known_calls": metrics.get("cost_known_calls"),
            "total_tokens": metrics.get("total_tokens"), "n_skill_invocations": metrics.get("n_skill_invocations"),
        })
    return measurements


def run_dokimi(*, python: Path, cli: Path, tasks_root: Path, skill_bundle: Path, skill_content: str,
               out_dir: Path, task_ids: list[str], model: str, reps: int, timeout_sec: int, phase: str,
               splits: list[str], optimizer_model: str | None = None, loading: str = "forced",
               forward_aws_credentials: bool = False) -> tuple[dict, str, Path]:
    cli = Path(cli).resolve(strict=True)
    # A venv Python is usually a symlink. Resolving it would lose the venv.
    python = Path(python).absolute()
    seed = Path(skill_bundle).resolve(strict=True)
    out = Path(out_dir).resolve()
    if out.is_relative_to(seed):
        raise ValueError("Dokimi rollout output must be outside the seed bundle")
    before = _bundle_hash(seed)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="dokimi-", dir=out))
    bundle = run / "skill"
    shutil.copytree(seed, bundle, symlinks=True)
    skill = bundle / "SKILL.md"
    if skill.is_symlink() or _bundle_hash(bundle) != before:
        raise ValueError(f"Could not take an independent snapshot of {seed}")
    original = skill.read_bytes()
    frontmatter = _FRONTMATTER.match(original)
    if not frontmatter:
        raise ValueError(f"Missing YAML frontmatter in {seed / 'SKILL.md'}")
    body = skill_content.encode("utf-8")
    skill.write_bytes(original[:frontmatter.end()] + body)

    harness = f"{LOADING_HARNESSES[loading]}:{bundle}"
    raw = run / "tasks.json"
    log = run / "dokimi.log"
    names = ",".join(task_ids)
    task_args = [f"--tasks={names}"] if names.startswith("-") else ["--tasks", names]
    argv = [str(python), str(cli), "tasks", "run", "--tasks-root", str(Path(tasks_root).resolve()),
            *task_args, "--harness", harness, "--model", model, "--reps", str(reps),
            "--out-dir", str(run / "trials"), "--out", str(raw), "--out-md", str(run / "tasks.md")]
    # Dokimi resolves an existing cwd-relative task name before searching --tasks-root.
    cwd = tasks_root if any((cli.parent / task).exists() for task in task_ids) else cli.parent
    allowed = _CHILD_ENV
    if forward_aws_credentials is True:
        _LOG.warning("Forwarding AWS credentials and profile settings to Dokimi")
        allowed = allowed | _AWS_CREDENTIALS
    env = {name: value for name, value in os.environ.items() if name in allowed}
    # The pinned CLI merges the user's Claude settings over the child environment.
    config = run / "claude-config"
    config.mkdir(mode=0o700)
    env["CLAUDE_CONFIG_DIR"] = str(config)
    manifest: dict[str, Any] = {
        "command": argv, "cwd": str(cwd), "timeout_sec": timeout_sec,
        "skillopt_commit": _revision(Path(__file__).parent), "dokimi_commit": _revision(cli.parent),
        "seed_bundle": str(seed), "seed_bundle_sha256": before, "candidate_bundle_sha256": _bundle_hash(bundle),
        "body_sha256": hashlib.sha256(body).hexdigest(), "skill_md_sha256": hashlib.sha256(skill.read_bytes()).hexdigest(),
        "task_ids": task_ids, "phase": phase, "splits": splits, "reps": reps,
        "target_model": model, "optimizer_model": optimizer_model, "harness": harness, "loading": loading,
    }
    manifest_path = run / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        # Container labels depend on the pinned CLI's naming convention.
        pinned = manifest["dokimi_commit"] == PINNED_COMMIT
        supervisor = Path(__file__).with_name("supervisor.py").resolve()
        with log.open("wb") as stream, subprocess.Popen(
            [sys.executable, "-I", str(supervisor), names if pinned else "", *argv],
            cwd=cwd, env=env, start_new_session=True, stdin=subprocess.PIPE,
            stdout=stream, stderr=subprocess.STDOUT,
        ) as process:
            try:
                status = process.wait(timeout=timeout_sec)
            finally:
                process.stdin.close()  # Signal the supervisor before waiting for teardown.
            if status:
                raise subprocess.CalledProcessError(status, argv)
        artifact = json.loads(raw.read_text(encoding="utf-8"))
        if not isinstance(artifact, dict) or not isinstance(artifact.get("results"), list):
            raise ValueError("Expected Dokimi task_runs.v1 results array")
        validate_schema(artifact, cli.parent / "dokimi/schemas/task_runs.v1.json")
        manifest["measurements"] = _measurements(artifact, env)
        manifest["solver_timeouts"] = sum(
            bool(row["metrics"].get("solver_timeout")) for row in artifact["results"]
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"Dokimi batch failed ({exc}). See {log} and {raw}") from exc
    finally:
        manifest["seed_bundle_sha256_after"] = after = _bundle_hash(seed)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if after != before:
            raise RuntimeError(f"Seed bundle changed during rollout: {seed}")
    return artifact, harness, run
