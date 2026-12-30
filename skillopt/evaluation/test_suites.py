"""Planning and execution for independent final test suites."""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    skill_content: str
    out_dir: str


@dataclass(frozen=True)
class SuitePlan:
    specs: tuple[SuiteSpec, ...]
    aliases: dict[str, str]
    output_dirs: dict[str, str]


def plan_test_suites(
    *,
    skill_init: str,
    best_skill: str,
    current_skill: str,
    out_root: str,
) -> SuitePlan:
    """Plan baseline/best/final tests and reuse identical skills."""
    specs: list[SuiteSpec] = []
    aliases: dict[str, str] = {}
    output_dirs: dict[str, str] = {}
    by_skill: dict[str, str] = {}

    candidates = (
        ("baseline", skill_init, "test_eval_baseline"),
        ("best", best_skill, "test_eval"),
        ("final", current_skill, "test_eval_final"),
    )
    for name, skill_content, directory in candidates:
        output_dirs[name] = os.path.join(out_root, directory)
        existing = by_skill.get(skill_content)
        if existing is not None:
            aliases[name] = existing
            continue
        by_skill[skill_content] = name
        specs.append(
            SuiteSpec(
                name=name,
                skill_content=skill_content,
                out_dir=output_dirs[name],
            )
        )
    return SuitePlan(
        specs=tuple(specs),
        aliases=aliases,
        output_dirs=output_dirs,
    )


def run_test_suites(
    specs: Sequence[SuiteSpec],
    runner: Callable[[SuiteSpec], Any],
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """Run independent test suites serially or with bounded concurrency."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1 or len(specs) <= 1:
        return {spec.name: runner(spec) for spec in specs}

    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(specs))) as executor:
        futures = {executor.submit(runner, spec): spec for spec in specs}
        try:
            for future in as_completed(futures):
                spec = futures[future]
                results[spec.name] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results
