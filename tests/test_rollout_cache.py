import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from skillopt.config import flatten_config, load_config
from skillopt.evaluation.rollout_cache import RolloutCache, build_rollout_cache_key


def test_rollout_cache_reuses_results_across_instances(tmp_path):
    calls = 0
    expected = [{"id": "1", "hard": 1, "soft": 1.0}]

    def loader():
        nonlocal calls
        calls += 1
        return [dict(row) for row in expected]

    first = RolloutCache(str(tmp_path / "cache"))
    assert first.run("same-key", loader) == expected

    second = RolloutCache(str(tmp_path / "cache"))
    assert second.run("same-key", loader) == expected
    assert calls == 1


def test_rollout_cache_key_changes_with_skill_or_items():
    common = {
        "adapter_name": "SearchQAAdapter",
        "split": "valid_seen",
        "items": [{"id": "1", "question": "Q"}],
        "skill_content": "# Skill\nA",
        "config": {"target_backend": "openai_chat", "target_model": "model-a"},
    }
    original = build_rollout_cache_key(**common)

    changed_skill = build_rollout_cache_key(
        **{**common, "skill_content": "# Skill\nB"}
    )
    changed_items = build_rollout_cache_key(
        **{**common, "items": [{"id": "2", "question": "Q"}]}
    )

    assert original != changed_skill
    assert original != changed_items


def test_rollout_cache_key_changes_with_seed():
    common = {
        "adapter_name": "SearchQAAdapter",
        "split": "val",
        "items": [{"id": "1", "question": "Q"}],
        "skill_content": "# Skill\nA",
    }

    assert build_rollout_cache_key(**common, config={"seed": 1}) != (
        build_rollout_cache_key(**common, config={"seed": 2})
    )


def test_rollout_cache_is_disabled_by_default():
    cfg = flatten_config(load_config("configs/_base_/default.yaml"))

    assert cfg["eval_cache"] is False


def test_rollout_cache_key_ignores_training_and_eval_scheduling():
    common = {
        "adapter_name": "SearchQAAdapter",
        "split": "val",
        "items": [{"id": "1", "question": "Q"}],
        "skill_content": "# Skill\nA",
        "config": {"target_model": "model-a", "workers": 4},
    }
    original = build_rollout_cache_key(**common)

    changed = build_rollout_cache_key(
        **{
            **common,
            "config": {
                **common["config"],
                "sequential_validation": True,
                "parallel_test_suites": True,
                "reflection_traj_char_budget": 1500,
                "codex_exec_app_server": True,
                "use_slow_update": True,
            },
        }
    )
    changed_model = build_rollout_cache_key(
        **{
            **common,
            "config": {**common["config"], "target_model": "model-b"},
        }
    )

    assert original == changed
    assert original != changed_model


def test_disabled_rollout_cache_always_calls_loader(tmp_path):
    calls = 0

    def loader():
        nonlocal calls
        calls += 1
        return [{"id": str(calls), "hard": 0, "soft": 0.0}]

    cache = RolloutCache(str(tmp_path / "cache"), enabled=False)
    cache.run("same-key", loader)
    cache.run("same-key", loader)

    assert calls == 2
    assert cache.stats()["loader_calls"] == 2
    assert cache.stats()["bypasses"] == 2
    assert not (tmp_path / "cache").exists()


def test_corrupt_rollout_cache_entry_is_recomputed(tmp_path):
    cache_dir = tmp_path / "cache"
    cache = RolloutCache(str(cache_dir))
    key = "corrupt-key"
    path = Path(cache.path_for_key(key))
    path.parent.mkdir(parents=True)
    path.write_text("{not-json", encoding="utf-8")

    calls = 0

    def loader():
        nonlocal calls
        calls += 1
        return [{"id": "1", "hard": 1, "soft": 1.0}]

    result = cache.run(key, loader)

    assert result == [{"id": "1", "hard": 1, "soft": 1.0}]
    assert calls == 1
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == result


def test_rollout_cache_coalesces_concurrent_same_key(tmp_path):
    cache = RolloutCache(str(tmp_path / "cache"))
    start = threading.Barrier(2)
    loader_started = threading.Event()
    release_loader = threading.Event()
    calls = 0

    def loader():
        nonlocal calls
        calls += 1
        loader_started.set()
        release_loader.wait(timeout=2)
        return [{"id": "1", "hard": 1, "soft": 1.0}]

    def run(_index):
        start.wait(timeout=2)
        return cache.run("same", loader)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, index) for index in range(2)]
        assert loader_started.wait(timeout=2)
        deadline = time.monotonic() + 2
        while cache.stats()["coalesced"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        release_loader.set()
        rows = [future.result(timeout=2) for future in futures]

    assert rows == [
        [{"id": "1", "hard": 1, "soft": 1.0}],
        [{"id": "1", "hard": 1, "soft": 1.0}],
    ]
    assert calls == 1
    assert cache.stats()["loader_calls"] == 1
    assert cache.stats()["coalesced"] == 1


def test_rollout_cache_stats_remain_consistent_under_concurrency(tmp_path):
    cache = RolloutCache(str(tmp_path / "cache"), enabled=False)

    def loader():
        return [{"id": "1", "hard": 1, "soft": 1.0}]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: cache.run("key", loader), range(200)))

    assert cache.stats()["loader_calls"] == 200
    assert cache.stats()["bypasses"] == 200
