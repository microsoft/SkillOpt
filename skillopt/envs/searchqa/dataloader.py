"""SearchQA task dataloader."""
from __future__ import annotations

from skillopt.datasets.base import SplitDataLoader, _load_json_or_jsonl


def _load_items(path: str) -> list[dict]:
    """Load items from a JSON or JSONL file."""
    return _load_json_or_jsonl(path)


class SearchQADataLoader(SplitDataLoader):
    """SearchQA dataloader.

    Each split directory (train/, val/, test/) contains a .json file —
    a JSON array of question items.
    """

    def load_raw_items(self, data_path: str) -> list[dict]:
        return _load_items(data_path)
