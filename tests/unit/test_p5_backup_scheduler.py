"""A transient startup failure must not defer P5 recovery checks for 12 hours."""

from unittest import TestCase
from unittest.mock import patch

from scripts import p5_backup_restore


class P5BackupSchedulerTest(TestCase):
    def test_scheduler_retries_failed_cycle_after_five_minutes(self):
        with patch("sys.argv", ["p5_backup_restore", "--directory", "/tmp/test-backup",
                                "--interval-hours", "12"]), \
             patch.object(p5_backup_restore, "run_once", side_effect=RuntimeError("db starting")), \
             patch.object(p5_backup_restore.time, "sleep", side_effect=StopIteration) as sleep:
            with self.assertRaises(StopIteration):
                p5_backup_restore.main()
        sleep.assert_called_once_with(300)

    def test_scheduler_keeps_normal_interval_after_success(self):
        with patch("sys.argv", ["p5_backup_restore", "--directory", "/tmp/test-backup",
                                "--interval-hours", "12"]), \
             patch.object(p5_backup_restore, "run_once"), \
             patch.object(p5_backup_restore.time, "sleep", side_effect=StopIteration) as sleep:
            with self.assertRaises(StopIteration):
                p5_backup_restore.main()
        sleep.assert_called_once_with(12 * 3600)
