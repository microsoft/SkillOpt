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


@pytest.mark.parametrize(
    "reply",
    [
        "Here is the ```python``` block:\n\n```python\nimport openpyxl\nprint(1)\n```",
        "Here is the script in a ```python``` block:\n```python\nimport openpyxl\nprint(1)\n```\nDone.",
        "```python```\n\n```python\nimport openpyxl\nprint(1)\n```",
        "A ```python``` block, not ```bash```:\n```\nimport openpyxl\nprint(1)\n```",
        "Here is the ```python``` block:\n\n```python\nimport openpyxl\nprint(1)",
    ],
    ids=["mention", "text-after", "mention-alone", "two-mentions", "unclosed-block"],
)
def test_inline_mention_of_a_fence_is_not_an_opening_fence(reply):
    # The prompts ask for "a ```python``` block", and replies repeat the phrase.
    assert extract_code(reply) == "import openpyxl\nprint(1)"


@pytest.mark.parametrize(
    "reply",
    [
        "Script: ```python\nprint(1)\n```\nOutput:\n```\n1\n```",
        "Uses `openpyxl`: ```python\nprint(1)\n```",
        "Uses ``openpyxl``: ```python\nprint(1)```",
        "1. Run:\n   ```python\n   print(1)\n   ```",
    ],
    ids=["after-text", "after-inline-code", "after-double-backticks", "indented"],
)
def test_fence_that_does_not_start_its_line_still_opens_a_block(reply):
    assert extract_code(reply) == "print(1)"


def test_unclosed_python_block_wins_over_an_earlier_shell_block():
    reply = "```bash\npip install openpyxl\n```\n```python\nimport openpyxl\nprint(1)"

    assert extract_code(reply) == "import openpyxl\nprint(1)"


def test_empty_block_is_skipped():
    reply = "```bash\npip install openpyxl\n```\n```python\n```\n```python\nprint(1)\n```"

    assert extract_code(reply) == "print(1)"


def test_python3_block_wins_over_a_later_unclosed_block():
    reply = "```python3\nprint(1)\n```\nExpected output:\n```\n1"

    assert extract_code(reply) == "print(1)"


@pytest.mark.parametrize("label", ["python3", "openpyxl"])
def test_inline_mention_before_a_block_with_another_label(label):
    reply = f"Here is the ```python``` block:\n\n```{label}\nprint(1)\n```"

    assert extract_code(reply) == "print(1)"


@pytest.mark.parametrize(
    "reply",
    [
        "```bash\npip install openpyxl\n```\n```python\n```",
        "```python\n```\n```bash\npip install openpyxl\n```",
    ],
    ids=["shell-first", "python-first"],
)
def test_empty_python_block_does_not_fall_back_to_the_shell_block(reply):
    assert extract_code(reply) == ""
