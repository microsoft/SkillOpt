"""Prepare the public SpreadsheetBench pilot from a local dataset and SkillOpt split manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks
from skillopt.envs.spreadsheetbench.rollout import _find_test_cases
from skillopt.envs.task_output import is_safe_task_id

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "configs/dokimi/spreadsheetbench"
_CELL = r"\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6}"
_CELL_RANGE = re.compile(rf"{_CELL}(?::{_CELL})?")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _answer_position(row):
    """Resolve the selected scoring ranges before writing the public panel."""
    position = row.get("answer_position")
    if not isinstance(position, str):
        raise ValueError(f"{row['id']}: missing answer_position")
    if row.get("answer_sheet") and "!" not in position:
        position = row["answer_sheet"] + "!" + position
    normalized = []
    for section in position.split(","):
        sheet, separator, cells = section.strip().partition("!")
        if not separator:
            cells = sheet
        cells = cells.strip().strip("'\"")
        if (separator and not sheet.strip().strip("'\"")) or not _CELL_RANGE.fullmatch(cells):
            raise ValueError(f"{row['id']}: invalid scored cell range {section!r}")
        c1, r1, c2, r2 = range_boundaries(cells)
        if not (1 <= c1 <= c2 <= 16384 and 1 <= r1 <= r2 <= 1048576):
            raise ValueError(f"{row['id']}: empty or out-of-bounds scored cell range {section!r}")
        normalized.append((sheet.strip() + "!" if separator else "") + cells.upper())
    return ",".join(normalized)


def _workbook_cases(directory):
    cases = _find_test_cases(str(directory))
    paired = {Path(path) for _, source, gold in cases for path in (source, gold)}
    for pattern in ("*_input.xlsx", "*_answer.xlsx", "*_init.xlsx", "*_golden.xlsx", "initial.xlsx", "golden.xlsx"):
        for path in directory.glob(pattern):
            if path not in paired:
                raise ValueError(f"{directory.name}: unmatched workbook {path.name}")
    if not cases:
        raise ValueError(f"Missing workbook cases for {directory.name}")
    return cases


def _validate_gold(gold, position):
    workbook = load_workbook(gold, read_only=True)
    try:
        for section in position.split(","):
            sheet = section.split("!", 1)[0].strip().strip("'\"") if "!" in section else workbook.sheetnames[0]
            if sheet not in workbook.sheetnames:
                raise ValueError(f"{gold}: missing scored worksheet {sheet!r}")
    finally:
        workbook.close()


def materialize(dataset, out, image, counts):
    if not image.startswith("sha256:") or len(image) != 71 or not all(c in "0123456789abcdef" for c in image[7:]):
        raise ValueError("Pass the local image ID returned by docker image inspect")
    if any(count < 1 for count in counts):
        raise ValueError("Supply a positive count per split")
    records = {str(r["id"]): r for r in json.loads((dataset / "dataset.json").read_text())}
    selection = {}
    for split, count in zip(("train", "val", "test"), counts):
        source = REPO / "data/spreadsheetbench_id_split" / split / "items.json"
        index = json.loads(source.read_text())
        if count > len(index):
            raise ValueError(f"Only {len(index)} items in {split}")
        selection[split] = {str(r["id"]): _answer_position(records[str(r["id"])]) for r in index[:count]}
    out.mkdir()
    try:
        _write_panel(dataset, out, image, selection, records)
    except BaseException:
        shutil.rmtree(out)
        raise


def _write_panel(dataset, out, image, selection, records):
    seed = REPO / "skillopt/envs/spreadsheetbench/skills/initial.md"
    bundle = out / "seed"
    bundle.mkdir()
    (bundle / "SKILL.md").write_bytes(
        b"---\nname: spreadsheet-manipulation\ndescription: Edit Excel workbooks using Python.\n---\n\n" + seed.read_bytes()
    )
    for phase in ("training", "holdout"):
        for split in ("train", "val", "test"):
            write(out / phase / "splits" / split / "items.json", [])
    manifest = {"image_id": image, "selection": "first N IDs in each released SkillOpt split", "splits": {}}
    for split, positions in selection.items():
        ids = list(positions)
        phase = out / ("holdout" if split == "test" else "training")
        entries = []
        native_entries = []
        for task_id in ids:
            if not is_safe_task_id(task_id):
                raise ValueError(f"Invalid dataset ID {task_id}")
            row = records[task_id]
            cases = _workbook_cases(dataset / "spreadsheet" / task_id)
            task = phase / "tasks" / task_id
            for folder in ("environment", "solution", "tests"):
                (task / folder).mkdir(parents=True)
            position = positions[task_id]
            (task / "instruction.md").write_text(
                row["instruction"] + "\n\nAnswer range: " + position
                + "\nWrite /app/solution.py using openpyxl or pandas. Read input.xlsx and save output.xlsx "
                "relative to the current directory (regular file, at most 64 MiB). We run the same script on each workbook in a fresh directory. "
                "The visible input.xlsx is the first case. The evaluator compares cached cell values.\n"
            )
            (task / "task.toml").write_text(
                'schema_version = "1.3"\n[environment]\nworkdir = "/app"\nnetwork_mode = "no-network"\n'
                f'docker_image = "{image}"\nmemory_mb = 3072\ncpus = 2\n'
                '[agent]\ntimeout_sec = 300\n[verifier]\ntimeout_sec = 240\n'
            )
            shutil.copyfile(cases[0][1], task / "environment/input.xlsx")
            for asset in ("test.sh", "verify.py", "read_output.py"):
                shutil.copy(ASSETS / asset, task / "tests" / asset)
            shutil.copy(REPO / "skillopt/envs/spreadsheetbench/evaluator.py", task / "tests")
            write(task / "tests/cases.json", {"answer_position": position, "cases": [n for n, _, _ in cases]})
            # Positive wiring control: replay the publisher's answer keyed by input hash.
            # Only docker-oracle receives these files; the coding agent sees the first input.
            for number, ip, gold in cases:
                _validate_gold(gold, position)
                dst = task / "tests" / number
                dst.mkdir()
                shutil.copyfile(ip, dst / "input.xlsx")
                shutil.copyfile(gold, dst / "answer.xlsx")
                key = hashlib.sha256(Path(ip).read_bytes()).hexdigest()
                oracle_answer = task / "solution" / (key + ".xlsx")
                if oracle_answer.exists():
                    matches, reason = compare_workbooks(str(gold), str(oracle_answer), position)
                    if not matches:
                        raise ValueError(f"{task_id} case {number}: identical input has conflicting gold ({reason})")
                else:
                    shutil.copyfile(gold, oracle_answer)
            (task / "solution/solve.sh").write_text(
                '#!/bin/sh\ncp /solution/*.xlsx /app/\ncat > /app/solution.py <<\'PYCODE\'\n'
                'import hashlib, shutil\nfrom pathlib import Path\n'
                'key = hashlib.sha256(Path("input.xlsx").read_bytes()).hexdigest()\n'
                'shutil.copyfile(Path("/app") / (key + ".xlsx"), "output.xlsx")\nPYCODE\n'
            )
            entries.append({"id": task_id, "task_type": "coding"})
            native_position = position
            if row.get("answer_sheet") and "!" not in row["answer_position"]:
                native_position = position.split("!", 1)[1]
            native_entries.append(dict(row, id=task_id, answer_position=native_position))
        write(phase / "splits" / split / "items.json", entries)
        write(out / "native-splits" / split / "items.json", native_entries)
        manifest["splits"][split] = ids
    write(out / "design.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--counts", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"), default=(2, 1, 4))
    args = parser.parse_args()
    materialize(args.dataset.resolve(), args.output.resolve(), args.image, args.counts)
