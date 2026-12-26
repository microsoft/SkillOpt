"""Measure reflection prompt deduplication and optional trajectory clipping."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.gradient.reflect import fmt_minibatch_trajectories


def main() -> None:
    shared_prompt = "SYSTEM CONTEXT " * 400
    conversation = [{"role": "assistant", "content": "TRAJECTORY " * 1200}]
    items = [{"id": str(index), "task_description": f"task {index}"} for index in range(8)]

    with tempfile.TemporaryDirectory(prefix="skillopt-prompt-bench-") as root:
        predictions = Path(root) / "predictions"
        for item in items:
            task_dir = predictions / item["id"]
            task_dir.mkdir(parents=True)
            (task_dir / "conversation.json").write_text(
                json.dumps(conversation),
                encoding="utf-8",
            )
            (task_dir / "target_system_prompt.txt").write_text(
                shared_prompt,
                encoding="utf-8",
            )

        deduped = fmt_minibatch_trajectories(items, str(predictions))
        clipped = fmt_minibatch_trajectories(
            items,
            str(predictions),
            max_chars_per_trajectory=2000,
        )

    naive_chars = len(shared_prompt) * len(items) + len(conversation[0]["content"]) * len(items)
    print(
        json.dumps(
            {
                "tasks": len(items),
                "naive_chars": naive_chars,
                "deduplicated_chars": len(deduped),
                "deduplicated_reduction": 1 - len(deduped) / naive_chars,
                "budgeted_chars": len(clipped),
                "budgeted_reduction": 1 - len(clipped) / naive_chars,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
