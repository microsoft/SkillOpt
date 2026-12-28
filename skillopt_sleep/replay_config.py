"""Read only the Sleep replay knobs from the SkillOpt checkout, never the target project."""
from __future__ import annotations

import os
from pathlib import Path

from skillopt_sleep.config import ConfigError

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
KEYS = (
    "SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS",
    "SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS",
    "SKILLOPT_SLEEP_WORKERS",
    "SKILLOPT_SLEEP_TIMEOUT_SCORE",
)


def _settings() -> dict[str, str]:
    # Sleep also runs from source with only the standard library installed.
    # Do not source the file, expand variables or import provider credentials.
    values = {}
    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read {ENV_FILE} as UTF-8") from exc
    for line in lines:
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        key = key.strip()
        if sep and key in KEYS:
            value = value.partition("#")[0].strip()
            if len(value) >= 2 and value[0] in {"'", '"'} and value[-1] == value[0]:
                value = value[1:-1]
            values[key] = value
    values.update({key: os.environ[key] for key in KEYS if key in os.environ})
    return values


def _positive(values: dict[str, str], key: str, default: int) -> int:
    value = values.get(key, "").strip()
    if not value:
        return default
    if not value.isdecimal() or int(value) < 1:
        raise ConfigError(f"{key} must be a positive integer")
    return int(value)


def workers() -> int:
    return _positive(_settings(), "SKILLOPT_SLEEP_WORKERS", 1)


def codex_settings() -> tuple[int, int, float | None]:
    values = _settings()
    timeout = _positive(values, "SKILLOPT_SLEEP_CODEX_TIMEOUT_SECONDS", 240)
    attempts = _positive(values, "SKILLOPT_SLEEP_CODEX_TIMEOUT_ATTEMPTS", 3)
    raw = values.get("SKILLOPT_SLEEP_TIMEOUT_SCORE", "").strip().lower() or "0"
    if raw == "exclude":
        return timeout, attempts, None
    try:
        score = float(raw)
    except ValueError:
        score = float("nan")
    if not 0 <= score <= 1:
        raise ConfigError("SKILLOPT_SLEEP_TIMEOUT_SCORE must be 'exclude' or a number from 0 to 1")
    return timeout, attempts, score
