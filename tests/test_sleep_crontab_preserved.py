"""Scheduling must leave the user's other crontab lines as they are.

`crontab -l` was decoded strictly, and every error meant "no crontab". So one
byte that is not valid in the locale's encoding, such as a Latin-1 umlaut in a
comment, deleted all other cron jobs: `schedule` wrote a crontab with only the
managed block and `unschedule --all` an empty one. Both reported success.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from skillopt_sleep import scheduler

# Enough of crontab(1) for the scheduler. The crontab is a file.
FAKE_CRONTAB = """#!/bin/sh
if [ "$1" = "-l" ]; then
    [ -f "$FAKE_CRONTAB_FILE" ] || { echo "no crontab for user" >&2; exit 1; }
    cat "$FAKE_CRONTAB_FILE"
else
    cat > "$FAKE_CRONTAB_FILE"
fi
"""


@unittest.skipIf(os.name == "nt", "cron entries are POSIX only")
class TestOtherCrontabLinesArePreserved(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.project = str(root / "app")
        self.crontab = root / "crontab.txt"
        command = root / "bin" / "crontab"
        command.parent.mkdir()
        command.write_text(FAKE_CRONTAB, encoding="utf-8")
        command.chmod(0o755)
        patch = mock.patch.dict(os.environ, {
            "PATH": f"{command.parent}{os.pathsep}{os.environ['PATH']}",
            "FAKE_CRONTAB_FILE": str(self.crontab),
        })
        patch.start()
        self.addCleanup(patch.stop)

    def _assert_preserved(self, own_lines: bytes):
        for all_projects in (False, True):
            self.crontab.write_bytes(own_lines)

            ok, msg = scheduler.schedule(self.project, backend="mock")
            self.assertTrue(ok, msg)
            self.assertEqual(len(scheduler.list_scheduled()), 1)
            self.assertTrue(self.crontab.read_bytes().startswith(own_lines), self.crontab.read_bytes())

            ok, msg = scheduler.unschedule(self.project, all_projects=all_projects)
            self.assertTrue(ok, msg)
            self.assertEqual(self.crontab.read_bytes(), own_lines)

    def test_bytes_in_another_encoding(self):
        self._assert_preserved(b"# t\xe4gliche Sicherung\n30 1 * * *  /usr/local/bin/backup.sh\n")

    def test_utf8(self):
        self._assert_preserved("# tägliche Sicherung\n30 1 * * *  /home/jürgen/backup.sh\n".encode())

    def test_characters_that_splitlines_treats_as_line_ends(self):
        self._assert_preserved("# a\x0cb\x85c\u2028d\n30 1 * * *  /usr/local/bin/backup.sh\n".encode())

    def test_no_crontab_yet(self):
        ok, msg = scheduler.schedule(self.project, backend="mock")

        self.assertTrue(ok, msg)
        self.assertEqual(len(scheduler.list_scheduled()), 1)

    def test_nothing_is_written_if_the_crontab_cannot_be_read(self):
        own_lines = b"30 1 * * *  /usr/local/bin/backup.sh\n"
        self.crontab.write_bytes(own_lines)
        real_run = subprocess.run

        def run(cmd, **kwargs):
            if cmd == ["crontab", "-l"]:
                raise OSError("Resource temporarily unavailable")
            return real_run(cmd, **kwargs)

        with mock.patch.object(scheduler.subprocess, "run", side_effect=run):
            for ok, msg in (
                scheduler.schedule(self.project, backend="mock"),
                scheduler.unschedule(self.project),
                scheduler.unschedule(all_projects=True),
            ):
                self.assertFalse(ok)
                self.assertIn("Failed to read crontab", msg)

        self.assertEqual(self.crontab.read_bytes(), own_lines)


if __name__ == "__main__":
    unittest.main()
