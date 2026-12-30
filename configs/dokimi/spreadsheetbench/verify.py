"""Run the submitted SpreadsheetBench program on every case in fresh directories."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluator import compare_workbooks

TESTS = Path(__file__).resolve().parent
APP = Path("/app")
LOG = Path("/logs/verifier")
SOLUTION_SECONDS = 40


def run_case(case, position):
    source = APP / "solution.py"
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False, "missing_solution"
    with os.fdopen(fd, "rb") as submission, tempfile.TemporaryDirectory() as directory:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False, "invalid_solution"
        work = Path(directory)
        shutil.copyfile(TESTS / case / "input.xlsx", work / "input.xlsx")
        with (work / "solution.py").open("wb") as dest:
            shutil.copyfileobj(submission, dest)
        os.chmod(work / "input.xlsx", 0o644)
        os.chmod(work / "solution.py", 0o644)
        os.chown(work, 65534, 65534)
        # Docker drops CAP_KILL. GNU timeout and the solution share a UID so
        # the time limit still produces a verdict. Harbor bounds the verifier.
        proc = subprocess.run(
            ["timeout", "--signal=KILL", str(SOLUTION_SECONDS), sys.executable, "solution.py"],
            cwd=work, user=65534, group=65534, extra_groups=[],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PATH": os.defpath, "HOME": directory, "OPENBLAS_NUM_THREADS": "1"},
        )
        if proc.returncode in (-9, 124, 137):
            return False, "solution_time_limit_or_killed"
        if proc.returncode:
            return False, "solution_exit"
        # The helper opens the submission as the solver user. Its stdout is a
        # verifier-owned snapshot outside the submission's working directory.
        with tempfile.NamedTemporaryFile(suffix=".xlsx") as snapshot:
            with (TESTS / "read_output.py").open("rb") as reader:
                copy = subprocess.run(
                    [sys.executable, "-I", "-S", "-"], cwd=work,
                    user=65534, group=65534, extra_groups=[], stdin=reader,
                    stdout=snapshot, stderr=subprocess.DEVNULL, env={},
                )
            if copy.returncode:
                return False, "invalid_output"
            ok, _ = compare_workbooks(str(TESTS / case / "answer.xlsx"), snapshot.name, position)
        return ok, "pass" if ok else "workbook_mismatch"


if __name__ == "__main__":
    spec = json.loads((TESTS / "cases.json").read_text())
    results = {case: run_case(case, spec["answer_position"]) for case in spec["cases"]}
    print("SPREADSHEET_CASES " + json.dumps(results, sort_keys=True), flush=True)
    (LOG / "reward.txt").write_text(str(int(all(ok for ok, _ in results.values()))))
