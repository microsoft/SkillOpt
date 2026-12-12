"""`unschedule` must say so when it removed nothing.

The cron branch returned "Removed." and the CLI exited 0 even when no managed
entry matched the project, for example when the project was scheduled under
another spelling of the same directory (a symlinked path). The nightly job,
possibly with --auto-adopt, kept running. The Windows branch already reports
a failure in this case.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

from skillopt_sleep import config, scheduler
from skillopt_sleep.__main__ import main


@unittest.skipIf(os.name == "nt", "cron entries are POSIX only")
class TestUnscheduleWithoutAMatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = os.path.realpath(tmp.name)
        self.project = os.path.join(root, "real", "app")
        os.makedirs(self.project)
        os.symlink(os.path.join(root, "real"), os.path.join(root, "link"))
        self.symlinked = os.path.join(root, "link", "app")

        self.crontab = "MAILTO=me\n"
        self.writes = 0

        def write(content):
            self.crontab = content
            self.writes += 1
            return True

        for patch in (
            mock.patch.object(scheduler.sys, "platform", "linux"),
            # Keep the CLI away from the user's own ~/.skillopt-sleep config.
            mock.patch.object(config, "HOME_STATE_DIR", os.path.join(root, "state")),
            mock.patch.object(scheduler, "_have_crontab", return_value=True),
            mock.patch.object(scheduler, "_read_crontab", side_effect=lambda: self.crontab),
            mock.patch.object(scheduler, "_write_crontab", side_effect=write),
        ):
            patch.start()
            self.addCleanup(patch.stop)

        ok, msg = scheduler.schedule(self.project, backend="mock", python="python3")
        self.assertTrue(ok, msg)
        self.writes = 0

    def test_unscheduling_another_spelling_reports_failure(self):
        ok, msg = scheduler.unschedule(self.symlinked)

        self.assertFalse(ok)
        self.assertEqual(msg, f"No scheduled entry for {self.symlinked}; nothing removed.")
        self.assertEqual(self.writes, 0)
        self.assertEqual(len(scheduler.list_scheduled()), 1)

    def test_cli_exits_non_zero_when_nothing_was_removed(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["unschedule", "--project", self.symlinked])

        self.assertEqual(rc, 1)
        self.assertIn("No scheduled entry", out.getvalue())

    def test_matching_project_is_still_removed(self):
        self.assertEqual(scheduler.unschedule(self.project), (True, "Removed."))
        self.assertEqual(scheduler.list_scheduled(), [])
        self.assertEqual(self.crontab, "MAILTO=me\n")

    def test_no_project_and_no_all_removes_nothing(self):
        self.assertEqual(scheduler.unschedule(), (False, "No project specified to unschedule."))
        self.assertEqual(self.writes, 0)


if __name__ == "__main__":
    unittest.main()
