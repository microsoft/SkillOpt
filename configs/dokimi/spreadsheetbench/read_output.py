# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
"""Stream one regular submitted workbook to the verifier, capped at 64 MiB."""
import os
import stat
import sys

MAX_BYTES = 64 * 1024 * 1024

flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
with os.fdopen(os.open("output.xlsx", flags), "rb") as source:
    info = os.fstat(source.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
        sys.exit(1)
    remaining = MAX_BYTES
    while chunk := source.read(min(1024 * 1024, remaining + 1)):
        remaining -= len(chunk)
        if remaining < 0:
            sys.exit(1)
        sys.stdout.buffer.write(chunk)
