#!/bin/bash
# Both paths are populated by the Harbor harness, after the solve.
set -eu
chmod 700 /tests /verifier /logs/verifier
# The pinned CLI treats an absent reward with exit 0 as a verifier error.
python /tests/verify.py || exit 0
