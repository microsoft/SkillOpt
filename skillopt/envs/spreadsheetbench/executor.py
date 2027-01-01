"""Execute LLM-generated Python code against an input xlsx to produce an output xlsx."""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import tokenize
from collections.abc import Iterator

RUNNER_TEMPLATE = textwrap.dedent(
    """
    import os, sys, traceback
    INPUT_PATH = {input_path!r}
    OUTPUT_PATH = {output_path!r}
    try:
    {user_code_indented}
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    """
)

# Variable names injected by the runner template; user assignments to these are stripped.
_PATH_VAR_NAMES = frozenset({"INPUT_PATH", "OUTPUT_PATH"})
# The old line filter also removes a path line that is itself invalid Python.
_PATH_ASSIGN_RE = re.compile(r"^\s*(INPUT_PATH|OUTPUT_PATH)\s*=\s*.+$", re.MULTILINE)
_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")

_GENERATED_CODE_ENV_PASSTHROUGH = (
    # Preserve interpreter/import behavior without inheriting API/cloud keys.
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    # Keep text I/O deterministic for non-ASCII spreadsheet content.
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    # Needed by executable lookup and CPython on some Windows installations.
    "SYSTEMDRIVE",
    "PATHEXT",
    "COMSPEC",
)


def _is_path_name(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id in _PATH_VAR_NAMES


def _is_removable_path_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return bool(stmt.targets) and all(_is_path_name(target) for target in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return stmt.value is not None and _is_path_name(stmt.target)
    return False


def _iter_suites(node: ast.AST) -> Iterator[list[ast.stmt]]:
    if isinstance(node, ast.Module):
        return
    # ast.walk visits except handlers and match cases, each with its own body.
    for attr in ("body", "orelse", "finalbody"):
        suite = getattr(node, attr, None)
        if isinstance(suite, list) and suite:
            yield suite


def _node_span(node: ast.AST, line_starts: list[int]) -> tuple[int, int]:
    start = line_starts[node.lineno - 1] + node.col_offset
    end = line_starts[node.end_lineno - 1] + node.end_col_offset
    return start, end


def _assignment_offsets(code: str, line_starts: list[int]) -> Iterator[int]:
    # StringIO splits on LF. A bare CR shifts token positions relative to the AST.
    if re.search(r"\r(?!\n)", code):
        raise ValueError("ambiguous line endings in chained assignment")
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.OP and tok.string == "=":
            yield line_starts[tok.start[0] - 1] + len(tok.line[: tok.start[1]].encode("utf-8"))


def _ends_with_unescaped_backslash(line: str) -> bool:
    stripped = line.rstrip("\r\n")
    return (len(stripped) - len(stripped.rstrip("\\"))) % 2 == 1


def _rewrite_path_assignments(code: str) -> str:
    tree = ast.parse(code)
    assignments: list[ast.Assign | ast.AnnAssign] = []
    need_pass: set[ast.stmt] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(_is_path_name(target) for target in node.targets):
            assignments.append(node)
        elif isinstance(node, ast.AnnAssign) and _is_removable_path_stmt(node):
            assignments.append(node)
        for suite in _iter_suites(node):
            if all(_is_removable_path_stmt(stmt) for stmt in suite):
                need_pass.add(suite[0])

    if not assignments:
        return code

    lines = _LINE_RE.findall(code)
    raw = code.encode("utf-8")
    line_starts: list[int] = []
    line_ends: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line.encode("utf-8"))
        line_ends.append(offset)

    # ast.walk is breadth first. Process edits in source order so mixed chains
    # can share one lazy token stream even when they occur in nested blocks.
    operators = _assignment_offsets(code, line_starts)
    chunks: list[bytes] = []
    cursor = 0
    for node in sorted(assignments, key=lambda stmt: (stmt.lineno, stmt.col_offset)):
        start, end = _node_span(node, line_starts)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        kept = [target for target in targets if not _is_path_name(target)]
        if kept:
            _, last_target_end = _node_span(targets[-1], line_starts)
            rhs_eq = next(pos for pos in operators if pos >= last_target_end)
            sources = []
            for target in kept:
                left, right = _node_span(target, line_starts)
                source = raw[left:right]
                # An AST span can drop outer parentheses joining several lines.
                # Without them, box followed by [i] can become two statements.
                if target.lineno != target.end_lineno:
                    ast.parse(source.decode("utf-8"), mode="eval")
                sources.append(source)
            replacement = b" = ".join(sources) + b" =" + raw[rhs_eq + 1 : end]
        else:
            line_start = line_starts[node.lineno - 1]
            end_line_end = line_ends[node.end_lineno - 1]
            prefix = raw[line_start:start]
            suffix = raw[end:end_line_end].rstrip(b"\r\n").lstrip(b" \t")
            is_full_line = prefix.strip(b" \t") == b"" and (suffix == b"" or suffix.startswith(b"#"))
            prev_continues = node.lineno > 1 and _ends_with_unescaped_backslash(lines[node.lineno - 2])
            if node in need_pass or not is_full_line or prev_continues:
                replacement = b"pass"
            else:
                start, end = line_start, end_line_end
                replacement = b""
        chunks.append(raw[cursor:start])
        chunks.append(replacement)
        cursor = end
    chunks.append(raw[cursor:])
    return b"".join(chunks).decode("utf-8")


def _strip_path_assignments(code: str) -> str:
    """Remove INPUT_PATH/OUTPUT_PATH assignments, or return the code unchanged if that fails."""
    try:
        cleaned = _rewrite_path_assignments(code)
        if cleaned != code:
            # Parsing alone misses invalid scopes, such as a lost nonlocal binding.
            compile(cleaned, "<spreadsheetbench>", "exec", dont_inherit=True)
        return cleaned
    except Exception:
        pass
    try:
        cleaned = _PATH_ASSIGN_RE.sub("", code)
        compile(cleaned, "<spreadsheetbench>", "exec", dont_inherit=True)
        return cleaned
    except Exception:
        return code


def generated_code_env(work_dir: str, temp_dir: str) -> dict[str, str]:
    """Return the minimal environment for LLM-generated spreadsheet Python.

    This prevents direct inheritance of parent-process credentials. It is not a
    filesystem, process, or network sandbox.
    """
    private_dir = os.path.abspath(work_dir or os.getcwd())
    private_temp = os.path.abspath(temp_dir)
    safe_env = {
        "PATH": os.environ.get("PATH") or os.defpath,
        "HOME": private_dir,
        "TMPDIR": private_temp,
    }
    for key in _GENERATED_CODE_ENV_PASSTHROUGH:
        value = os.environ.get(key)
        if value:
            safe_env[key] = value
    if os.name == "nt":
        system_root = (
            os.environ.get("SYSTEMROOT")
            or os.environ.get("SystemRoot")
            or os.environ.get("WINDIR")
            or ""
        )
        safe_env.update({
            "SYSTEMROOT": system_root,
            "USERPROFILE": private_dir,
            "TEMP": private_temp,
            "TMP": private_temp,
            "APPDATA": private_temp,
            "LOCALAPPDATA": private_temp,
        })
    return {key: value for key, value in safe_env.items() if value}


def run_generated_code(code: str, input_path: str, output_path: str, timeout: int | None = 120) -> tuple[bool, str]:
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    cleaned = _strip_path_assignments(code)
    indented = textwrap.indent(cleaned, "    ")
    script = RUNNER_TEMPLATE.format(
        input_path=input_path,
        output_path=output_path,
        user_code_indented=indented,
    )
    # Keep the runner and scratch files out of the result directory. Environment
    # scrubbing prevents direct credential inheritance; it is not a filesystem,
    # process, or network sandbox.
    with tempfile.TemporaryDirectory(
        prefix="skillopt-generated-", ignore_cleanup_errors=True
    ) as temp_dir:
        runner = os.path.join(temp_dir, "runner.py")
        with open(runner, "w", encoding="utf-8") as f:
            f.write(script)
        safe_env = generated_code_env(output_dir, temp_dir)
        try:
            proc = subprocess.run(
                [sys.executable, runner],
                capture_output=True,
                text=True,
                timeout=timeout if timeout and timeout > 0 else None,
                env=safe_env,
            )
            if proc.returncode != 0:
                return False, (proc.stdout + "\n" + proc.stderr).strip()
            if not os.path.exists(output_path):
                return False, "output file was not created"
            return True, ""
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"
