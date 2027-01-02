"""Compare one-shot CLI and persistent app-server Codex transports on SearchQA.

App-server results use ``pool-cold``/``pool-warm`` labels because they describe
worker-pool state. Provider caches are not reset between transports; run one
transport per process when a stricter cold comparison is needed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import eval_only  # noqa: E402
from skillopt import model as model_module  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--items", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--app-server-workers", type=int)
    parser.add_argument(
        "--transport",
        choices=("both", "cli", "app-server"),
        default="both",
        help=(
            "Run one transport or both in order; use separate invocations when "
            "provider-cache isolation matters"
        ),
    )
    return parser.parse_args()


def _sum_trace_tokens(out_root: Path) -> tuple[int, int]:
    total = 0
    missing = 0
    for raw_path in out_root.rglob("codex_raw.txt"):
        raw = raw_path.read_text(encoding="utf-8", errors="replace")
        matches = re.findall(r"(?m)^tokens used\s*$\s*^([0-9][0-9,]*)\s*$", raw)
        if not matches:
            missing += 1
            continue
        total += int(matches[-1].replace(",", ""))
    return total, missing


def _run_eval(args: argparse.Namespace, *, app_server: bool, out_root: Path) -> list[str]:
    app_server_workers = args.app_server_workers or args.workers
    previous_argv = sys.argv
    sys.argv = [
        "scripts/eval_only.py",
        "--config",
        str(PROJECT_ROOT / "configs/searchqa/default.yaml"),
        "--skill",
        str(PROJECT_ROOT / "skillopt/envs/searchqa/skills/initial.md"),
        "--target_backend",
        "codex_exec",
        "--target_model",
        args.model,
        "--reasoning_effort",
        args.effort,
        "--codex_exec_path",
        "codex",
        "--codex_exec_sandbox",
        "workspace-write",
        "--codex_exec_use_sdk",
        "cli",
        "--codex_exec_reasoning_effort",
        args.effort,
        "--codex_exec_approval_policy",
        "never",
        "--codex_exec_app_server",
        str(app_server).lower(),
        "--codex_exec_app_server_workers",
        str(app_server_workers),
        "--split",
        "val",
        "--test_env_num",
        str(args.items),
        "--workers",
        str(args.workers),
        "--split_mode",
        "split_dir",
        "--split_dir",
        str(args.split_dir.resolve()),
        "--out_root",
        str(out_root.resolve()),
    ]
    command = [sys.executable, *sys.argv]
    try:
        eval_only.main()
    finally:
        sys.argv = previous_argv
    return command


def _run_once(
    args: argparse.Namespace,
    *,
    transport: str,
    state: str,
) -> dict[str, Any]:
    out_root = args.out_root.resolve() / f"{transport}-{state}"
    if out_root.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {out_root}")
    model_module.reset_token_tracker()
    started = time.perf_counter()
    command = _run_eval(
        args,
        app_server=transport == "app-server",
        out_root=out_root,
    )
    elapsed = time.perf_counter() - started
    summary = json.loads((out_root / "eval_summary.json").read_text(encoding="utf-8"))
    trace_tokens, missing_token_traces = _sum_trace_tokens(out_root)
    return {
        "transport": transport,
        "state": state,
        "elapsed_s": elapsed,
        "hard": summary["hard"],
        "soft": summary["soft"],
        "n_items": summary["n_items"],
        "trace_tokens": trace_tokens,
        "missing_token_traces": missing_token_traces,
        "tracked_tokens": model_module.get_token_summary(),
        "command": command,
        "out_root": str(out_root),
    }


def main() -> None:
    args = _parse_args()
    transports = ("cli", "app-server") if args.transport == "both" else (args.transport,)
    records = []
    for transport in transports:
        states = ("cold", "warm") if transport == "cli" else ("pool-cold", "pool-warm")
        records.extend(
            _run_once(args, transport=transport, state=state)
            for state in states
        )
    print("PARITY_RUN_RESULTS=" + json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    main()
