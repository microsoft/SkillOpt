import threading
from pathlib import Path

from skillopt.evaluation.test_suites import SuiteSpec, plan_test_suites, run_test_suites


def test_plan_deduplicates_identical_test_skills(tmp_path):
    plan = plan_test_suites(
        skill_init="# initial\n",
        best_skill="# initial\n",
        current_skill="# initial\n",
        out_root=str(tmp_path),
    )

    assert [spec.name for spec in plan.specs] == ["baseline"]
    assert plan.aliases == {"best": "baseline", "final": "baseline"}


def test_plan_keeps_distinct_final_skill(tmp_path):
    plan = plan_test_suites(
        skill_init="# initial\n",
        best_skill="# best\n",
        current_skill="# final\n",
        out_root=str(tmp_path),
    )

    assert [spec.name for spec in plan.specs] == ["baseline", "best", "final"]
    assert plan.aliases == {}


def test_run_test_suites_overlaps_when_parallel_enabled():
    barrier = threading.Barrier(3, timeout=2)
    specs = [
        SuiteSpec(name, f"# {name}\n", f"/tmp/{name}")
        for name in ("baseline", "best", "final")
    ]

    def runner(spec):
        barrier.wait()
        return [{"id": spec.name, "hard": 1, "soft": 1.0}]

    results = run_test_suites(specs, runner, workers=3)

    assert set(results) == {"baseline", "best", "final"}
    assert all(row[0]["id"] == name for name, row in results.items())


def test_run_test_suites_stays_serial_by_default():
    active = 0
    max_active = 0
    lock = threading.Lock()
    specs = [
        SuiteSpec(name, f"# {name}\n", str(Path("/tmp") / name))
        for name in ("baseline", "best", "final")
    ]

    def runner(spec):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            return [{"id": spec.name, "hard": 1, "soft": 1.0}]
        finally:
            with lock:
                active -= 1

    run_test_suites(specs, runner, workers=1)

    assert max_active == 1
