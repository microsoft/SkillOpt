"""extract_code returns the code in a fenced block, including an unclosed one.

A reply cut off at the token limit can open a ```python fence and never close
it. Before the fix, extract_code returned the whole reply in that case, so the
fence line and any prose before it were run as Python and failed with a
SyntaxError.
"""

import pytest

from skillopt.envs.spreadsheetbench.codegen_agent import extract_code


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("```python\nprint(1)\n```", "print(1)"),
        ("Plan first.\n```python\nx = 1\n```\nThat is all.", "x = 1"),
        ("Plan first.\n```\nx = 1\n```", "x = 1"),
    ],
)
def test_closed_block_returns_only_the_code(reply, expected):
    assert extract_code(reply) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            "Plan.\n```python\nimport openpyxl\nwb = openpyxl.load_workbook(INPUT_PATH)",
            "import openpyxl\nwb = openpyxl.load_workbook(INPUT_PATH)",
        ),
        ("```python\nprint(1)\nprint(2)", "print(1)\nprint(2)"),
    ],
)
def test_unclosed_block_returns_the_code_after_the_fence(reply, expected):
    extracted = extract_code(reply)

    assert extracted == expected
    assert "```" not in extracted


def test_reply_without_a_fence_is_returned_stripped():
    assert extract_code("  x = 1\n") == "x = 1"
