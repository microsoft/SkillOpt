"""Console encoding for the command line.

This is a copy of ``skillopt.utils.console``, because SkillOpt-Sleep doesn't
depend on the research package.
"""

from __future__ import annotations

import sys
from typing import Any


def force_utf8_stdout_stderr() -> None:
    """Best-effort switch of ``stdout``/``stderr`` to UTF-8.

    On Windows, output to a pipe or a file uses the ANSI code page by default.
    ``print`` raises ``UnicodeEncodeError`` for characters that it doesn't
    contain, such as the arrows in the report.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure: Any = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "").replace("_", "") == "utf8":
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError, TypeError):
            pass
