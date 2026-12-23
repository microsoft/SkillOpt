from __future__ import annotations

import ast
import csv
from pathlib import Path

from skillopt.datasets.base import SplitDataLoader


def _answer_list(values: list | tuple) -> list[str]:
    return [str(item).strip() for item in values if str(item).strip()]


def _parse_answers(raw: object) -> list[str]:
    """Return the gold answers of a CSV or JSON row.

    The answer column holds a list literal (``['1,234', '1234']``), a quoted
    string, or one plain answer. Only a list or quoted literal is evaluated: a
    plain answer such as ``1,234`` or ``0.50`` would otherwise become the tuple
    ``(1, 234)`` or the float ``0.5``.
    """
    if isinstance(raw, (list, tuple)):
        return _answer_list(raw)
    text = "" if raw is None else str(raw).strip()
    if not text:
        return []
    if text[0] not in "[\"'":
        return [text]
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return [text]
    if isinstance(parsed, list):
        return _answer_list(parsed)
    return [str(parsed).strip()]


def _extract_document_path(question: str) -> tuple[str, str]:
    marker = "document_path:"
    if marker not in question:
        return question.strip(), ""
    main, tail = question.split(marker, 1)
    return main.strip(), tail.strip()


def _normalize_row(row: dict) -> dict:
    question_text, document_path = _extract_document_path(str(row.get("question") or ""))
    raw = next((row[key] for key in ("answers", "answer", "ground_truth") if row.get(key) not in (None, "")), None)
    answers = _parse_answers(raw)
    image_path = str(row.get("image_path") or document_path or "").strip()
    task_type = str(row.get("topic") or row.get("category") or "docvqa").strip() or "docvqa"
    return {
        "id": str(row.get("questionId") or row.get("id") or "").strip(),
        "question": question_text,
        "answer": answers[0] if answers else "",
        "answers": answers,
        "task_type": task_type,
        "subtask": task_type,
        "image_paths": [image_path] if image_path else [],
        "image_path": image_path,
        "questionId": str(row.get("questionId") or "").strip(),
        "docId": str(row.get("docId") or "").strip(),
        "ucsf_document_id": str(row.get("ucsf_document_id") or "").strip(),
        "ucsf_document_page_no": str(row.get("ucsf_document_page_no") or "").strip(),
        "source_split": str(row.get("source_split") or "").strip(),
    }


class DocVQADataLoader(SplitDataLoader):
    def load_raw_items(self, data_path: str) -> list[dict]:
        path = Path(data_path)
        if path.suffix.lower() == ".csv" and path.is_file():
            with path.open(encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        return super().load_raw_items(data_path)

    def load_split_items(self, split_path: str) -> list[dict]:
        path = Path(split_path)
        csv_files = sorted(path.glob("*.csv"))
        # A ratio split always writes items.json, even when the source was CSV.
        items_path = path / "items.json"
        if items_path.is_file() and (self.split_mode == "ratio" or not csv_files):
            rows = self.load_raw_items(str(items_path))
        elif csv_files:
            rows = self.load_raw_items(str(csv_files[0]))
        else:
            raise FileNotFoundError(f"No .csv file or items.json found in {split_path}")
        return [_normalize_row(row) for row in rows]
