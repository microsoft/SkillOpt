"""Tests for AST-based INPUT_PATH/OUTPUT_PATH stripping in spreadsheetbench.executor."""

from __future__ import annotations

import ast
import tokenize
from unittest.mock import patch

import pytest

from skillopt.envs.spreadsheetbench.executor import _strip_path_assignments, run_generated_code


def test_strips_simple_and_annotated_assignments():
    code = (
        'INPUT_PATH = "wrong_in.xlsx"\n'
        'OUTPUT_PATH: str = "wrong_out.xlsx"\n'
        "result = (INPUT_PATH, OUTPUT_PATH)\n"
    )
    cleaned = _strip_path_assignments(code)

    assert "wrong_in.xlsx" not in cleaned
    assert "wrong_out.xlsx" not in cleaned
    assert "result = (INPUT_PATH, OUTPUT_PATH)" in cleaned
    ast.parse(cleaned)


def test_strips_multiline_assignments_without_leaving_fragments():
    code = (
        "INPUT_PATH = (\n"
        '    "part_a/"\n'
        '    "wrong_in.xlsx"\n'
        ")\n"
        "OUTPUT_PATH = os.path.join(\n"
        '    "/tmp",\n'
        '    "wrong_out.xlsx",\n'
        ")\n"
        "print(INPUT_PATH, OUTPUT_PATH)\n"
    )
    cleaned = _strip_path_assignments(code)

    assert cleaned == "print(INPUT_PATH, OUTPUT_PATH)\n"
    ast.parse(cleaned)


def test_indented_sole_statement_blocks_stay_valid_python():
    code = (
        "if True:\n"
        '    INPUT_PATH = "wrong_in.xlsx"\n'
        '    OUTPUT_PATH = "wrong_out.xlsx"\n'
        "def f():\n"
        '    INPUT_PATH = "nested.xlsx"\n'
        "try:\n"
        '    OUTPUT_PATH = "try.xlsx"\n'
        "except Exception:\n"
        '    INPUT_PATH = "except.xlsx"\n'
        "print(INPUT_PATH, OUTPUT_PATH)\n"
    )
    cleaned = _strip_path_assignments(code)

    assert "wrong_in.xlsx" not in cleaned
    assert "wrong_out.xlsx" not in cleaned
    assert "nested.xlsx" not in cleaned
    assert "try.xlsx" not in cleaned
    assert "except.xlsx" not in cleaned
    ast.parse(cleaned)


def test_strips_indented_assignment_inside_main_guard():
    code = (
        'if __name__ == "__main__":\n'
        '    INPUT_PATH = "wrong_in.xlsx"\n'
        "    out = INPUT_PATH\n"
    )
    cleaned = _strip_path_assignments(code)

    assert "wrong_in.xlsx" not in cleaned
    assert "out = INPUT_PATH" in cleaned
    ast.parse(cleaned)


def test_handles_inline_and_semicolon_statements_and_non_ascii():
    code = (
        'if True: INPUT_PATH = "bad.xlsx"\n'
        'label = "路径"; INPUT_PATH = "bad2.xlsx"; OUTPUT_PATH = "bad3.xlsx"\n'
    )
    cleaned = _strip_path_assignments(code)

    assert cleaned == 'if True: pass\nlabel = "路径"; pass; pass\n'
    ast.parse(cleaned)


def test_preserves_strings_comments_and_keyword_arguments():
    code = (
        '# INPUT_PATH = "comment.xlsx"\n'
        'note = """\n'
        'INPUT_PATH = "literal.xlsx"\n'
        'OUTPUT_PATH = "literal_out.xlsx"\n'
        '"""\n'
        'cfg = dict(INPUT_PATH="kw.xlsx")\n'
        "INPUT_PATH: str\n"
    )
    cleaned = _strip_path_assignments(code)

    assert cleaned == code


def test_mixed_chained_assignment_keeps_other_targets_and_parentheses():
    code = (
        "saved = INPUT_PATH = (\n"
        '    "dir/"\n'
        '    "file.xlsx"\n'
        ")\n"
        'INPUT_PATH = OUTPUT_PATH = "drop.xlsx"\n'
        "assert saved == 'dir/file.xlsx'\n"
    )
    cleaned = _strip_path_assignments(code)

    assert "INPUT_PATH" not in cleaned
    assert "OUTPUT_PATH" not in cleaned
    assert "drop.xlsx" not in cleaned
    ns: dict[str, object] = {}
    exec(cleaned, ns)
    assert ns["saved"] == "dir/file.xlsx"


def test_mixed_chains_use_one_token_stream_in_source_order():
    code = (
        'if True:\n'
        '    inner = INPUT_PATH = "first"\n'
        'prefix = "路径"; OUTPUT_PATH = outer = "second"\n'
        'if True:\n'
        '    a = INPUT_PATH = b = "last"\n'
    )
    with patch.object(tokenize, "generate_tokens", wraps=tokenize.generate_tokens) as streams:
        cleaned = _strip_path_assignments(code)

    assert "INPUT_PATH" not in cleaned and "OUTPUT_PATH" not in cleaned
    namespace: dict[str, object] = {}
    exec(cleaned, namespace)
    assert [namespace[key] for key in ("inner", "outer", "a", "b")] == ["first", "second", "last", "last"]
    assert streams.call_count <= 1


def test_match_case_with_only_path_assignments_stays_valid():
    code = (
        "match value:\n"
        "    case 0:\n"
        '        INPUT_PATH: str = "in.xlsx"\n'
        '        OUTPUT_PATH = "out.xlsx"\n'
        "    case _:\n"
        "        saved = INPUT_PATH\n"
    )
    cleaned = _strip_path_assignments(code)
    assert ".xlsx" not in cleaned
    assert "saved = INPUT_PATH" in cleaned
    ast.parse(cleaned)


def test_empty_input_is_unchanged():
    assert _strip_path_assignments("") == ""


def test_mixed_chain_preserves_a_multiline_subscript_target():
    code = "box = [0]\nbox[\n    0\n] = INPUT_PATH = 7\n"
    cleaned = _strip_path_assignments(code)
    assert "INPUT_PATH" not in cleaned
    namespace: dict[str, object] = {}
    exec(cleaned, namespace)
    assert namespace["box"] == [7]


def test_keeps_code_when_stripping_would_remove_a_nonlocal_binding():
    code = (
        "def outer():\n"
        '    INPUT_PATH = "input.xlsx"\n'
        "    def inner():\n"
        "        nonlocal INPUT_PATH\n"
        "        return INPUT_PATH\n"
    )
    compile(code, "<original>", "exec", dont_inherit=True)
    assert _strip_path_assignments(code) == code


def test_returns_unparseable_code_unchanged():
    code = 'INPUT_PATH = (\n    "unterminated.xlsx"\n'
    assert _strip_path_assignments(code) == code


@pytest.mark.parametrize(
    ("code", "expected_saved"),
    [
        (
            'saved = (\n    INPUT_PATH  # note = x\n) = "dir/file.xlsx"\n',
            "dir/file.xlsx",
        ),
        (
            'INPUT_PATH = (\n    saved  # a = b\n) = "x"\n',
            "x",
        ),
        (
            'prefix = "路径"; saved = (\n    INPUT_PATH  # note = x\n) = "dir/file.xlsx"\n',
            "dir/file.xlsx",
        ),
    ],
)
def test_mixed_chained_assignment_ignores_equals_in_comments(code, expected_saved):
    cleaned = _strip_path_assignments(code)

    assert "INPUT_PATH" not in cleaned
    ns: dict[str, object] = {}
    exec(cleaned, ns)
    assert ns["saved"] == expected_saved


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_line_after_explicit_continuation_becomes_pass(newline):
    code = f'x = 1; \\{newline}    INPUT_PATH = "bad.xlsx"{newline}'
    cleaned = _strip_path_assignments(code)

    assert "bad.xlsx" not in cleaned
    assert cleaned == f"x = 1; \\{newline}    pass{newline}"
    ast.parse(cleaned)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_run_generated_code_uses_runner_paths(tmp_path, newline):
    in_path = tmp_path / "in.xlsx"
    out_path = tmp_path / "out.xlsx"
    in_path.write_text("ok", encoding="utf-8")
    code = newline.join([
        'if True:',
        '    INPUT_PATH = (',
        '        "wrong_in.xlsx"',
        '    )',
        'with open(INPUT_PATH, encoding="utf-8") as src, open(OUTPUT_PATH, "w", encoding="utf-8") as dst:',
        '    dst.write(src.read())',
    ]) + newline

    ok, err = run_generated_code(code, str(in_path), str(out_path), timeout=30)

    assert ok, err
    assert out_path.read_text(encoding="utf-8") == "ok"


@pytest.mark.parametrize(
    "code",
    [
        "a = 1\rb = 2\nx = INPUT_PATH = s\n",
        "(\n    box\n    .value\n) = INPUT_PATH = 1\n",
        "#\r#\nx = INPUT_PATH = 12345\ny                 = 0\n",
        "box = [0]\ni = 0\n(box\n[i]) = INPUT_PATH = [7]\n",
    ],
    ids=["mixed-line-endings", "parenthesized-multiline-target", "shifted-operator", "split-subscript"],
)
def test_returns_code_unchanged_when_rewrite_fails(code):
    ast.parse(code)
    assert _strip_path_assignments(code) == code


@pytest.mark.parametrize("error", [ValueError, RecursionError, MemoryError])
def test_uses_line_filter_when_parser_raises(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    code = 'INPUT_PATH = "wrong_in.xlsx"\nprint(INPUT_PATH)\n'
    with monkeypatch.context() as patch:
        patch.setattr(ast, "parse", fail)
        cleaned = _strip_path_assignments(code)

    assert cleaned == "\nprint(INPUT_PATH)\n"


@pytest.mark.parametrize(
    "path_line",
    [
        "INPUT_PATH = <input path>",
        "INPUT_PATH = /data/in.xlsx",
        r'INPUT_PATH = "C:\Users\me\in.xlsx"',
    ],
)
def test_removes_path_line_that_is_invalid_python(tmp_path, path_line):
    code = f"{path_line}\nwith open(OUTPUT_PATH, 'w') as f:\n    f.write(INPUT_PATH)\n"
    output = tmp_path / "out.txt"

    assert run_generated_code(code, "real_in.xlsx", str(output)) == (True, "")
    assert output.read_text() == "real_in.xlsx"
