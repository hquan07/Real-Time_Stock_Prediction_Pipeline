"""Same-host P3 copies are create-only and restorable after each evidence change."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.p3_local_backup_cycle import assess_health, run_cycle


def write_pair(source: Path, session: str) -> None:
    (source / "p3-actions").mkdir(parents=True, exist_ok=True)
    (source / "p3-daily-manifests").mkdir(parents=True, exist_ok=True)
    (source / "p3-actions" / f"{session}.json").write_text(
        json.dumps({"session": session}))
    (source / "p3-daily-manifests" / f"{session}.json").write_text(
        json.dumps({"report": {"cutoff_session": session}}))


class P3LocalBackupCycleTest(unittest.TestCase):
    def test_cycle_restores_idempotently_and_tracks_new_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source", root / "other-folder"
            write_pair(source, "2026-12-04")
            first = run_cycle(source, destination)
            self.assertEqual(first["status"], "same_host_restore_verified")
            self.assertEqual(first["latest_complete_session"], "2026-12-04")
            self.assertEqual(first["file_count"], 2)
            self.assertEqual(assess_health(source, destination,
                                           now=datetime.now(timezone.utc))["status"], "ok")
            repeated = run_cycle(source, destination)
            self.assertEqual(repeated["bundle"], first["bundle"])
            write_pair(source, "2026-12-07")
            self.assertEqual(assess_health(source, destination,
                                           now=datetime.now(timezone.utc))["status"], "alert")
            second = run_cycle(source, destination)
            self.assertNotEqual(second["bundle"], first["bundle"])
            self.assertTrue(Path(first["bundle"]).is_dir())
            self.assertEqual(second["file_count"], 4)
            self.assertEqual(assess_health(source, destination,
                                           now=datetime.now(timezone.utc))["status"], "ok")
            (Path(second["bundle"]) / "evidence/p3-actions/2026-12-07.json").write_text("corrupt")
            self.assertEqual(assess_health(source, destination,
                                           now=datetime.now(timezone.utc))["code"],
                             "p3_local_backup_unverified")

    def test_source_and_destination_cannot_be_the_same_tree(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            write_pair(source, "2026-12-04")
            with self.assertRaisesRegex(ValueError, "separate"):
                run_cycle(source, source / "nested")


if __name__ == "__main__":
    unittest.main()
