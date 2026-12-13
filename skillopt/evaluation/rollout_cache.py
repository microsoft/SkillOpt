"""Persistent cache for deterministic evaluation rollouts.

Evaluation calls often repeat exactly the same task set and skill document
across resume runs or baseline/best comparisons. This cache stores only the
evaluation result rows. Cache misses keep their normal task artifacts; cache
hits skip environment construction and do not recreate per-task files.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

_CACHE_VERSION = 2
_VOLATILE_CONFIG_KEYS = {
    "accumulation",
    "analyst_workers",
    "batch_size",
    "codex_exec_app_server",
    "codex_exec_app_server_workers",
    "codex_exec_use_sdk",
    "data_path",
    "edit_budget",
    "eval_cache",
    "eval_cache_dir",
    "eval_test",
    "failure_only",
    "gate_metric",
    "gate_mixed_weight",
    "longitudinal_pair_policy",
    "longitudinal_parse_retries",
    "longitudinal_traj_char_budget",
    "lr_control_mode",
    "lr_scheduler",
    "max_concurrent_requests",
    "merge_batch_size",
    "min_edit_budget",
    "min_learning_rate",
    "minibatch_size",
    "num_epochs",
    "out_root",
    "parallel_test_suites",
    "reflection_traj_char_budget",
    "sel_env_num",
    "semantic_density_weight",
    "sequential_confidence",
    "sequential_min_items",
    "sequential_probe_fraction",
    "sequential_validation",
    "skill_init",
    "skill_aware_appendix_source",
    "skill_aware_consolidate_threshold",
    "skill_update_mode",
    "slow_update_gate_with_selection",
    "slow_update_samples",
    "split_dir",
    "split_output_dir",
    "steps_per_epoch",
    "test_suite_workers",
    "test_env_num",
    "train_size",
    "use_gate",
    "use_meta_skill",
    "use_semantic_density",
    "use_skill_aware_reflection",
    "use_slow_update",
}
_SECRET_KEY_PARTS = ("api_key", "password", "secret", "token")


def build_rollout_cache_key(
    *,
    adapter_name: str,
    split: str,
    items: list[Any],
    skill_content: str,
    config: dict[str, Any],
) -> str:
    """Return a stable key for one evaluation batch and skill."""
    safe_config = {}
    for key, value in sorted(config.items()):
        if key in _VOLATILE_CONFIG_KEYS:
            continue
        if any(part in key.lower() for part in _SECRET_KEY_PARTS):
            value = "<redacted>"
        safe_config[key] = value
    payload = {
        "version": _CACHE_VERSION,
        "adapter": adapter_name,
        "split": split,
        "items": items,
        "skill": skill_content,
        "config": safe_config,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RolloutCache:
    """Read and write evaluation results under a content-addressed directory."""

    def __init__(self, cache_dir: str, *, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        self._lock = threading.Lock()
        self._inflight: dict[str, Future[list[dict]]] = {}
        self.hits = 0
        self.misses = 0
        self.coalesced = 0
        self.loader_calls = 0
        self.bypasses = 0
        self.write_errors = 0

    def path_for_key(self, key: str) -> str:
        return os.path.join(self.cache_dir, key[:2], f"{key}.json")

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hits": self.hits,
                "misses": self.misses,
                "coalesced": self.coalesced,
                "loader_calls": self.loader_calls,
                "bypasses": self.bypasses,
                "write_errors": self.write_errors,
            }

    def run(self, key: str | None, loader: Callable[[], list[dict]]) -> list[dict]:
        if not self.enabled or key is None:
            with self._lock:
                self.bypasses += 1
                self.loader_calls += 1
            return loader()

        owner = False
        with self._lock:
            cached = self._load(key)
            if cached is not None:
                self.hits += 1
                return cached
            future = self._inflight.get(key)
            if future is not None:
                self.coalesced += 1
            else:
                future = Future()
                self._inflight[key] = future
                self.misses += 1
                self.loader_calls += 1
                owner = True

        if not owner:
            return future.result()

        try:
            results = loader()
            self._store(key, results)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        else:
            future.set_result(results)
            return results
        finally:
            with self._lock:
                if self._inflight.get(key) is future:
                    self._inflight.pop(key, None)

    def _load(self, key: str) -> list[dict] | None:
        path = self.path_for_key(key)
        try:
            with open(path, encoding="utf-8") as handle:
                row = json.load(handle)
        except (OSError, ValueError, TypeError):
            return None
        if (
            not isinstance(row, dict)
            or row.get("version") != _CACHE_VERSION
            or row.get("key") != key
            or not isinstance(row.get("results"), list)
        ):
            return None
        return row["results"]

    def _store(self, key: str, results: list[dict]) -> None:
        path = self.path_for_key(key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{key[:12]}-",
                suffix=".tmp",
                dir=os.path.dirname(path),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "version": _CACHE_VERSION,
                            "key": key,
                            "results": results,
                        },
                        handle,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
        except (OSError, TypeError, ValueError):
            with self._lock:
                self.write_errors += 1
