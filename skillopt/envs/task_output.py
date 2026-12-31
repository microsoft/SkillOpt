from __future__ import annotations

import hashlib
import json
import os
import re
from typing import TextIO

_SAFE_TASK_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def is_safe_task_id(task_id: str) -> bool:
    """Return whether a task id is safe as one portable path segment."""
    value = str(task_id)
    return bool(_SAFE_TASK_ID.match(value)) and ".." not in value


def task_output_segment(task_id: str, *, map_unsafe: bool = False) -> str:
    """Return the stable directory segment for a task id."""
    value = str(task_id)
    if is_safe_task_id(value):
        return value
    if not map_unsafe:
        raise ValueError(f"unsafe task id: {value!r}")
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"_mapped-{digest}"


def confined_task_output_dir(
    out_root: str,
    task_id: str,
    *,
    map_unsafe: bool = False,
) -> str:
    """Return a task directory confined below ``out_root/predictions``."""
    predictions = os.path.join(os.path.abspath(out_root), "predictions")
    destination = os.path.join(
        predictions,
        task_output_segment(task_id, map_unsafe=map_unsafe),
    )
    if os.path.commonpath(
        [os.path.realpath(predictions), os.path.realpath(destination)]
    ) != os.path.realpath(predictions):
        raise ValueError(f"task output escapes predictions: {destination!r}")
    return destination


def confined_legacy_task_output_dir(out_root: str, task_id: str) -> str:
    """Return an existing raw-id task directory without allowing an escape."""
    predictions = os.path.join(os.path.abspath(out_root), "predictions")
    destination = os.path.join(predictions, str(task_id))
    if os.path.commonpath(
        [os.path.realpath(predictions), os.path.realpath(destination)]
    ) != os.path.realpath(predictions):
        raise ValueError(f"legacy task output escapes predictions: {destination!r}")
    return destination


def resume_batch(
    items: list[dict], results_path: str, *, encoding: str | None = None
) -> tuple[list[dict], list[dict]]:
    """Return saved results for the requested tasks and items still to run."""
    if not os.path.exists(results_path):
        return [], items
    requested = {str(item["id"]) for item in items}
    existing: list[dict] = []
    done_ids: set[str] = set()
    # A truncated character can otherwise abort decoding of the whole buffer.
    # Reject only the damaged line, without replacing bytes in a saved answer.
    with open(results_path, encoding=encoding, errors="surrogateescape") as f:
        for line in f:
            if re.search(r"[\udc80-\udcff]", line):
                continue
            try:
                row = json.loads(line)
                task_id = str(row["id"])
            except (ValueError, KeyError, TypeError, RecursionError):
                continue
            if task_id in requested:
                existing.append(row)
                done_ids.add(task_id)
    return existing, [item for item in items if str(item["id"]) not in done_ids]


def open_results_for_append(results_path: str, *, encoding: str | None = None) -> TextIO:
    """Open a results file for appending, first ending a last row that has no newline."""
    unterminated = False
    if os.path.exists(results_path) and os.path.getsize(results_path) > 0:
        with open(results_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            unterminated = f.read(1) != b"\n"
    outf = open(results_path, "a", encoding=encoding)
    if unterminated:
        outf.write("\n")
    return outf
