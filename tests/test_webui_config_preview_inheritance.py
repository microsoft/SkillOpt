"""The WebUI config preview must resolve ``_base_`` inheritance like training does.

Training and the launch preflight load configs through ``skillopt.config``,
which merges ``_base_`` files. The preview used a bare ``yaml.safe_load`` and
showed only the child's keys. These tests use synthetic configs only.
"""

from __future__ import annotations

import sys
import types
import unittest.mock as mock

import pytest
import yaml


@pytest.fixture
def webui(monkeypatch, tmp_path):
    fake_gradio = types.ModuleType("gradio")
    fake_gradio.themes = types.SimpleNamespace(Soft=lambda **kw: mock.MagicMock())
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    import skillopt_webui.app as app

    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    return app


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_config_preview_includes_inherited_keys_and_child_override_wins(webui, tmp_path):
    """A child config with a relative ``_base_`` previews the merged config."""
    _write(
        tmp_path / "configs" / "_base_" / "default.yaml",
        "model:\n"
        "  backend: synthetic_backend\n"
        "  name: base-model\n"
        "optimizer:\n"
        "  lr_scheduler: cosine\n"
        "evaluation:\n"
        "  gate_metric: score\n",
    )
    _write(
        tmp_path / "configs" / "demo" / "default.yaml",
        "_base_: ../_base_/default.yaml\n"
        "\n"
        "model:\n"
        "  name: child-model\n",
    )

    preview = webui.config_preview("configs/demo/default.yaml")
    shown = yaml.safe_load(preview)

    assert not preview.startswith("Error:"), preview
    assert shown["model"]["backend"] == "synthetic_backend"
    assert shown["optimizer"]["lr_scheduler"] == "cosine"
    assert shown["evaluation"]["gate_metric"] == "score"
    assert shown["model"]["name"] == "child-model"
    assert "_base_" not in shown


def test_config_preview_flat_config_unchanged(webui, tmp_path):
    """A flat config with no ``_base_`` previews exactly as it always has."""
    source = (
        "name: flat-demo\n"
        "model:\n"
        "  backend: synthetic_backend\n"
        "train:\n"
        "  num_steps: 3\n"
    )
    _write(tmp_path / "configs" / "flat.yaml", source)

    preview = webui.config_preview("configs/flat.yaml")

    expected = yaml.dump(yaml.safe_load(source), default_flow_style=False, sort_keys=False)
    assert preview == expected
