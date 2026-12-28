"""A config key that nothing reads must say so instead of being silently ignored."""

import warnings

from skillopt.config import load_config


def _write(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_structured_meta_learning_rate_warns(tmp_path):
    path = _write(tmp_path, "optimizer:\n  meta_learning_rate: 2\n")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_config(path)

    messages = [str(w.message) for w in caught]
    assert any("optimizer.meta_learning_rate" in m and "no effect" in m for m in messages)


def test_override_meta_learning_rate_warns(tmp_path):
    path = _write(tmp_path, "optimizer:\n  learning_rate: 4\n")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_config(path, overrides=["optimizer.meta_learning_rate=2"])

    messages = [str(w.message) for w in caught]
    assert any("optimizer.meta_learning_rate" in m for m in messages)


def test_config_without_the_key_does_not_warn(tmp_path):
    path = _write(tmp_path, "optimizer:\n  learning_rate: 4\n")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_config(path)

    assert not [w for w in caught if "no effect" in str(w.message)]
