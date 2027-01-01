"""Load a config like ``scripts/train.py`` does and print its backends and endpoints.

The WebUI runs this with the training environment before each launch.
"""

import json
import sys
from pathlib import Path

# train.py is launched by path, so import it from its own folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def _role_backends(cfg: dict) -> dict[str, str]:
    """Each role's backend, normalized and checked as set_optimizer_backend and
    set_target_backend do (e.g. ``qwen`` -> ``qwen_chat``)."""
    from skillopt.model.backend_config import (
        SUPPORTED_OPTIMIZER_BACKENDS,
        SUPPORTED_TARGET_BACKENDS,
    )
    from skillopt.model.common import normalize_backend_name

    backends = {}
    for role, supported in (
        ("optimizer", SUPPORTED_OPTIMIZER_BACKENDS),
        ("target", SUPPORTED_TARGET_BACKENDS),
    ):
        backend = normalize_backend_name(cfg.get(f"{role}_backend") or "openai_chat")
        if backend not in supported:
            raise ValueError(
                f"Unsupported {role} backend: {backend!r}. Supported values are {', '.join(sorted(supported))}."
            )
        backends[role] = backend
    return backends


def check(argv: list[str]) -> dict:
    try:
        import train
    except Exception as exc:
        return {"error": f"Invalid training environment: {exc}\nCheck your shell, .env and .secrets/*.env."}
    try:
        cfg = train.load_config(train.parse_args(argv))
        backends = _role_backends(cfg)
    except Exception as exc:
        return {"error": f"Invalid config: {exc}"}
    # The rest of the config can hold API keys.
    endpoints = {k: v for k, v in cfg.items() if str(k).endswith(("_endpoint", "_base_url"))}
    return {"backends": backends, "endpoints": endpoints}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1:]), default=str))
