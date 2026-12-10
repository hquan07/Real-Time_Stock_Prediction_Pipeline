"""Capacity alerts retain original backup files for operator review."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.p5_backup_capacity import assess, check_status, write_status


class P5BackupCapacityTest(unittest.TestCase):
    def test_low_disk_and_old_dump_alert_without_deleting(self):
        now = datetime.now(timezone.utc)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db, p3, p2 = root / "db", root / "p3", root / "p2"
            db.mkdir()
            p3.mkdir()
            p2.mkdir()
            dump = db / "old.dump"
            dump.write_bytes(b"verified")
            old = (now - timedelta(days=31)).timestamp()
            os.utime(dump, (old, old))
            bundle = p3 / "2026-12-08-bundle"
            bundle.mkdir()
            (bundle / "manifest.json").write_text("{}")
            p2_bundle = p2 / "20261208-bundle"
            p2_bundle.mkdir()
            (p2_bundle / "manifest.json").write_text("{}")
            expired = (now - timedelta(days=181)).timestamp()
            os.utime(p2_bundle, (expired, expired))
            with patch("scripts.p5_backup_capacity.shutil.disk_usage",
                       return_value=SimpleNamespace(total=100 * 1024**3,
                                                    free=5 * 1024**3)):
                report = assess(db, p3, now=now, p2=p2)
            self.assertIn("database_backup_disk_low", report["alerts"])
            self.assertIn("p3_backup_disk_low", report["alerts"])
            self.assertIn("p2_backup_disk_low", report["alerts"])
            self.assertIn("p2_backup_retention_review_due", report["alerts"])
            self.assertIn("database_backup_retention_review_due", report["alerts"])
            self.assertTrue(dump.is_file())
            self.assertTrue(bundle.is_dir())
            status = root / "status.json"
            write_status(status, report)
            self.assertEqual(check_status(status, now=now)["status"], "alert")


if __name__ == "__main__":
    unittest.main()
