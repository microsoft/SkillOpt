"""Benchmark real SearchQA rollouts across transport and microbatch settings."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.config import flatten_config, load_config
from skillopt.envs.searchqa.rollout import run_batch
from skillopt.model import (
    configure_codex_exec_from_config,
    get_token_summary,
    reset_token_tracker,
    set_target_backend,
    set_target_deployment,
)
from skillopt.model.request_budget import configure_request_budget


def _load_items(split_dir: Path, split: str, limit: int) -> list[dict]:
    items = json.loads((split_dir / split / "items.json").read_text(encoding="utf-8"))
    return items[:limit] if limit else items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/searchqa/default.yaml")
    parser.add_argument("--split-dir", default="data/searchqa_bench60_split")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--max-concurrent-requests", type=int, default=0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--app-server", action="store_true")
    parser.add_argument("--exec-timeout", type=int, default=300)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    cfg = flatten_config(
        load_config(
            args.config,
            overrides=[
                f"model.codex_exec_app_server={str(args.app_server).lower()}",
                f"model.codex_exec_app_server_workers={args.workers}",
                "model.codex_exec_use_sdk=false",
                "model.codex_exec_reasoning_effort=low",
                "model.codex_exec_sandbox=read-only",
            ],
        )
    )
    configure_codex_exec_from_config(cfg)
    configure_request_budget(args.max_concurrent_requests)
    set_target_backend("codex_exec")
    set_target_deployment(args.model)
    items = _load_items(Path(args.split_dir), args.split, args.limit)

    runs = []
    with tempfile.TemporaryDirectory(
        prefix="skillopt-searchqa-bench-",
        ignore_cleanup_errors=True,
    ) as root:
        for repeat in range(args.repeat):
            reset_token_tracker()
            started = time.perf_counter()
            rows = run_batch(
                items,
                str(Path(root) / f"run-{repeat}"),
                "Answer from the supplied SearchQA context and use <answer> tags.",
                workers=args.workers,
                exec_timeout=args.exec_timeout,
                task_timeout=args.exec_timeout + 60,
                rollout_microbatch_size=args.microbatch_size,
            )
            elapsed = time.perf_counter() - started
            tokens = get_token_summary()["_total"]
            runs.append(
                {
                    "repeat": repeat + 1,
                    "wall_s": round(elapsed, 3),
                    "hard": sum(int(row.get("hard", 0)) for row in rows) / max(len(rows), 1),
                    "agent_ok": sum(bool(row.get("agent_ok")) for row in rows),
                    "items": len(rows),
                    "failures": [
                        str(row.get("fail_reason", ""))
                        for row in rows
                        if not row.get("agent_ok")
                    ][:5],
                    "tokens": tokens,
                }
            )

    walls = [run["wall_s"] for run in runs]
    report = {
        "transport": "app-server" if args.app_server else "cli",
        "microbatch_size": args.microbatch_size,
        "workers": args.workers,
        "items": len(items),
        "repeat": args.repeat,
        "median_wall_s": statistics.median(walls),
        "min_wall_s": min(walls),
        "max_wall_s": max(walls),
        "mean_hard": statistics.mean(run["hard"] for run in runs),
        "runs": runs,
    }
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
