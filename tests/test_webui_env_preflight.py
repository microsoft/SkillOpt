import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip("gradio")

from skillopt_webui import app as webui_app


def _write_config(tmp_path, model):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / "demo.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "model": model,
            "env": {"name": "searchqa"},
        }),
        encoding="utf-8",
    )
    return "configs/demo.yaml"


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _clear_azure_endpoints(monkeypatch):
    for name in (
        "AZURE_OPENAI_ENDPOINT",
        "OPTIMIZER_AZURE_OPENAI_ENDPOINT",
        "TARGET_AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_OPTIMIZER_ENDPOINT",
        "AZURE_OPENAI_TARGET_ENDPOINT",
        "QWEN_CHAT_BASE_URL",
        "OPTIMIZER_QWEN_CHAT_BASE_URL",
        "TARGET_QWEN_CHAT_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _write_backend_config(tmp_path, backend=None, **model):
    """A config that sets model.backend (or the given model keys) on top of
    the shipped defaults."""
    base_dir = tmp_path / "configs" / "_base_"
    base_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(_REPO_ROOT / "configs" / "_base_" / "default.yaml", base_dir / "default.yaml")
    if backend:
        model["backend"] = backend
    (tmp_path / "configs" / "mine.yaml").write_text(
        yaml.safe_dump({"_base_": "_base_/default.yaml", "model": model, "env": {"name": "searchqa"}}),
        encoding="utf-8",
    )
    return "configs/mine.yaml"


def test_build_training_env_loads_project_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "\n".join([
            "export QWEN_CHAT_BASE_URL=http://qwen.example/v1",
            "QWEN_CHAT_MODEL=test-model",
            "QWEN_CHAT_API_KEY='secret-value'",
        ]),
        encoding="utf-8",
    )

    env = webui_app.build_training_env()

    assert env["QWEN_CHAT_BASE_URL"] == "http://qwen.example/v1"
    assert env["QWEN_CHAT_MODEL"] == "test-model"
    assert env["QWEN_CHAT_API_KEY"] == "secret-value"


def test_preflight_reports_missing_openai_chat_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_config(
        tmp_path,
        {
            "backend": "qwen",
            "optimizer_backend": "openai_chat",
            "target_backend": "openai_chat",
        },
    )

    error = webui_app.validate_training_config(config_path, {})

    # train.py runs the target on qwen_chat; only the optimizer needs Azure.
    assert "missing Azure/OpenAI-compatible endpoint for optimizer." in error
    assert "the target uses qwen_chat, but the optimizer still uses openai_chat" in error


def test_preflight_reports_unreachable_qwen_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(webui_app, "_can_connect_to_url", lambda _url: False)
    config_path = _write_config(
        tmp_path,
        {
            "backend": "qwen",
            "optimizer_backend": "qwen_chat",
            "target_backend": "qwen_chat",
            "qwen_chat_base_url": "http://127.0.0.1:9/v1",
        },
    )

    error = webui_app.validate_training_config(config_path, {})

    assert "cannot connect to qwen_chat endpoint" in error
    assert "127.0.0.1:9" in error


def test_preflight_accepts_reachable_qwen_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    seen_urls = []
    monkeypatch.setattr(webui_app, "_can_connect_to_url", lambda url: seen_urls.append(url) or True)
    config_path = _write_config(
        tmp_path,
        {
            "optimizer_backend": "qwen_chat",
            "target_backend": "qwen_chat",
            "qwen_chat_base_url": "http://qwen.example/v1",
        },
    )

    assert webui_app.validate_training_config(config_path, {}) is None
    assert seen_urls == ["http://qwen.example/v1", "http://qwen.example/v1"]


@pytest.mark.parametrize("backend", ["claude", "codex", "copilot", "openai_compatible"])
def test_preflight_follows_model_backend_for_both_roles(tmp_path, monkeypatch, backend):
    # train.py runs both roles on these backends, so no Azure endpoint is needed.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_backend_config(tmp_path, backend)

    assert webui_app.validate_training_config(config_path, {}) is None


# No _base_, so nothing sets model.backend; an empty role falls back to openai_chat.
@pytest.mark.parametrize("model", [{}, {"target_backend": None}])
def test_preflight_without_model_backend_still_needs_an_endpoint(tmp_path, monkeypatch, model):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_config(tmp_path, model)

    error = webui_app.validate_training_config(config_path, {})

    assert "missing Azure/OpenAI-compatible endpoint for optimizer, target." in error
    assert "Note:" not in error


def test_preflight_applies_model_backend_from_the_launch_overrides(tmp_path, monkeypatch):
    # The overrides go to the loader as the same --cfg-options the launch uses.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_backend_config(tmp_path)

    assert webui_app.validate_training_config(config_path, {"model.backend": "codex"}) is None


@pytest.mark.parametrize(
    ("model", "target"),
    [
        ({"backend": "claude_code_exec"}, "claude_code_exec"),
        ({"target_backend": "claude_code_exec"}, "claude_code_exec"),
        ({"backend": "cursor_exec"}, "cursor_exec"),
        ({"target_backend": "copilot_exec"}, "copilot_exec"),
    ],
)
def test_preflight_keeps_the_optimizer_on_openai_chat_for_a_target_only_backend(tmp_path, monkeypatch, model, target):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_backend_config(tmp_path, **model)

    error = webui_app.validate_training_config(config_path, {})

    assert "missing Azure/OpenAI-compatible endpoint for optimizer." in error
    assert f"the target uses {target}" in error


@pytest.mark.parametrize("key", ["optimizer_azure_openai_endpoint", "azure_openai_endpoint"])
def test_preflight_ignores_a_blank_configured_azure_endpoint(tmp_path, monkeypatch, key):
    # Training strips it and then has no endpoint for the optimizer.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_backend_config(tmp_path, "claude_code_exec", **{key: " "})

    error = webui_app.validate_training_config(config_path, {})

    assert "missing Azure/OpenAI-compatible endpoint for optimizer." in error


def test_preflight_accepts_a_configured_azure_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    endpoint = {"optimizer_azure_openai_endpoint": "https://example.openai.azure.com/"}
    config_path = _write_backend_config(tmp_path, "claude_code_exec", **endpoint)

    assert webui_app.validate_training_config(config_path, {}) is None


def test_preflight_accepts_the_role_first_azure_endpoint_name(tmp_path, monkeypatch):
    # azure_openai.py reads AZURE_OPENAI_OPTIMIZER_ENDPOINT as well.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_OPTIMIZER_ENDPOINT", "https://example.openai.azure.com/")
    config_path = _write_backend_config(tmp_path, "claude_code_exec")

    assert webui_app.validate_training_config(config_path, {}) is None


def test_preflight_probes_the_qwen_url_training_uses(tmp_path, monkeypatch):
    # configure_qwen_chat applies model.qwen_chat_base_url over TARGET_QWEN_CHAT_BASE_URL.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("TARGET_QWEN_CHAT_BASE_URL", "http://env-qwen.example/v1")
    seen_urls = []
    monkeypatch.setattr(webui_app, "_can_connect_to_url", lambda url: seen_urls.append(url) or True)
    config_path = _write_backend_config(tmp_path, "qwen", qwen_chat_base_url="http://yaml-qwen.example/v1")

    assert webui_app.validate_training_config(config_path, {}) is None
    assert seen_urls == ["http://yaml-qwen.example/v1"]


def test_preflight_normalizes_a_role_backend_alias(tmp_path, monkeypatch):
    # Training runs target_backend: qwen as qwen_chat, so its server is checked.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setattr(webui_app, "_can_connect_to_url", lambda url: False)
    config_path = _write_backend_config(tmp_path, "claude", target_backend="qwen")

    error = webui_app.validate_training_config(config_path, {})

    assert "cannot connect to qwen_chat endpoint for target=http://localhost:8000/v1." in error


def test_preflight_reports_a_malformed_qwen_url(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    config_path = _write_backend_config(tmp_path, "qwen", qwen_chat_base_url="http://localhost:bad/v1")

    error = webui_app.validate_training_config(config_path, {})

    assert "cannot connect to qwen_chat endpoint for target=http://localhost:bad/v1." in error


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"backend": "claude", "target_backend": "codex"}, "Unsupported target backend: 'codex'"),
        (
            {"optimizer_backend": "azure", "target_backend": "claude_chat"},
            "Unsupported optimizer backend: 'azure_openai'",
        ),
        # cursor_exec is a target-only backend.
        (
            {"optimizer_backend": "cursor_exec", "target_backend": "claude_chat"},
            "Unsupported optimizer backend: 'cursor_exec'",
        ),
    ],
)
def test_preflight_rejects_a_role_backend_training_rejects(tmp_path, monkeypatch, model, message):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    config_path = _write_backend_config(tmp_path, **model)

    error = webui_app.validate_training_config(config_path, {})

    assert error.startswith("❌ Invalid config: " + message)


def test_preflight_strips_the_configured_qwen_url(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    seen_urls = []
    monkeypatch.setattr(webui_app, "_can_connect_to_url", lambda url: seen_urls.append(url) or True)
    config_path = _write_backend_config(tmp_path, "qwen", qwen_chat_base_url="http://qwen.example/v1 ")

    assert webui_app.validate_training_config(config_path, {}) is None
    assert seen_urls == ["http://qwen.example/v1"]


def test_preflight_loads_a_symlinked_config_as_the_launch_does(tmp_path, monkeypatch):
    # The launch passes the path as given, so _base_ is found next to the link.
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    _write_backend_config(tmp_path)  # configs/_base_/default.yaml
    for folder, model in (("one", "model:\n  backend: claude\n"), ("two", "")):
        (tmp_path / "configs" / folder).mkdir()
        (tmp_path / "configs" / folder / "base.yaml").write_text(
            f"_base_: ../_base_/default.yaml\n{model}env:\n  name: searchqa\n", encoding="utf-8"
        )
    (tmp_path / "configs" / "one" / "preset.yaml").write_text("_base_: base.yaml\n", encoding="utf-8")
    try:
        (tmp_path / "configs" / "two" / "linked.yaml").symlink_to(tmp_path / "configs" / "one" / "preset.yaml")
    except OSError:
        pytest.skip("symlinks are not available")

    assert webui_app.validate_training_config("configs/one/preset.yaml", {}) is None
    error = webui_app.validate_training_config("configs/two/linked.yaml", {})
    assert "missing Azure/OpenAI-compatible endpoint for optimizer, target." in error


def test_preflight_ignores_a_bad_value_that_dotenv_fixes(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.setenv("QWEN_CHAT_TEMPERATURE", "bad")
    (tmp_path / ".env").write_text("QWEN_CHAT_TEMPERATURE=0.7\n", encoding="utf-8")
    config_path = _write_backend_config(tmp_path, "claude")

    assert webui_app.validate_training_config(config_path, {}, webui_app.build_training_env()) is None


def test_preflight_reports_a_bad_value_in_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    monkeypatch.delenv("QWEN_CHAT_TEMPERATURE", raising=False)
    (tmp_path / ".env").write_text("QWEN_CHAT_TEMPERATURE=bad\n", encoding="utf-8")
    config_path = _write_backend_config(tmp_path, "claude")

    error = webui_app.validate_training_config(config_path, {}, webui_app.build_training_env())

    assert error.startswith("❌ Invalid training environment: could not convert string to float: 'bad'")


def test_preflight_reports_an_argparse_error(tmp_path, monkeypatch):
    monkeypatch.setattr(webui_app, "PROJECT_ROOT", tmp_path)
    _clear_azure_endpoints(monkeypatch)
    config_path = _write_backend_config(tmp_path, "claude")

    error = webui_app.validate_training_config(config_path, {"--not-an-option": "1"})

    assert error.startswith("❌ Invalid config: ")
    assert "argument --cfg-options: expected at least one argument" in error
