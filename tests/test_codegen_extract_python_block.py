"""extract_code returns the Python block when a shell block comes first.

A reply that shows a shell command before the script, such as
```bash ... ``` followed by a ```python``` block, used to return the shell
text, which the executor ran as Python and failed with a SyntaxError.
"""

import pytest

from skillopt.envs.spreadsheetbench.codegen_agent import extract_code


@pytest.mark.parametrize(
    "reply",
    [
        "First install:\n```bash\npip install openpyxl\n```\nThen run:\n```python\nimport openpyxl\nprint(1)\n```",
        "```sh\npip install openpyxl\n```\n```py\nimport openpyxl\nprint(1)\n```",
        "Shell first:\n```console\n$ pip install openpyxl\n```\n```Python\nimport openpyxl\nprint(1)\n```",
    ],
)
def test_python_block_wins_over_an_earlier_shell_block(reply):
    assert extract_code(reply) == "import openpyxl\nprint(1)"


def test_python_block_first_is_returned_unchanged():
    reply = "```python\nimport openpyxl\nprint(1)\n```\n```bash\npip install openpyxl\n```"

    assert extract_code(reply) == "import openpyxl\nprint(1)"


def test_unlabelled_block_is_still_accepted():
    reply = "Here:\n```\nprint(1)\n```"

    assert extract_code(reply) == "print(1)"


def test_reply_with_only_a_shell_block_keeps_the_previous_behaviour():
    reply = "```bash\npip install openpyxl\n```"

    assert extract_code(reply) == "pip install openpyxl"


def test_reply_without_a_fence_is_returned_stripped():
    assert extract_code("  print(1)\n") == "print(1)"
