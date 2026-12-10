"""A portable P3 evidence bundle must survive restore and reject corruption."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.p3_evidence_backup import create_bundle, digest, restore_bundle, verify_bundle


class P3EvidenceBackupTest(unittest.TestCase):
    def test_create_restore_and_detect_corruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            actions = source / "p3-actions"
            manifests = source / "p3-daily-manifests"
            actions.mkdir(parents=True)
            manifests.mkdir()
            (actions / "2026-12-04.json").write_text(
                json.dumps({"session": "2026-12-04", "rows": ["AAPL"]}))
            (manifests / "2026-12-04.json").write_text(
                json.dumps({"report": {"cutoff_session": "2026-12-04"}}))
            bundle = root / "bundle"
            created = create_bundle(source, bundle)
            manifest_hash = digest(bundle / "manifest.json")
            self.assertEqual(created["latest_complete_session"], "2026-12-04")
            self.assertEqual(verify_bundle(bundle, manifest_sha256=manifest_hash)["file_count"], 2)
            destination = root / "restored"
            restore_bundle(bundle, destination, manifest_sha256=manifest_hash)
            self.assertEqual((destination / "p3-actions" / "2026-12-04.json").read_bytes(),
                             (actions / "2026-12-04.json").read_bytes())
            with self.assertRaises(FileExistsError):
                restore_bundle(bundle, destination)
            manifest = json.loads((bundle / "manifest.json").read_text())
            manifest["created_at"] = "tampered"
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "manifest checksum mismatch"):
                verify_bundle(bundle, manifest_sha256=manifest_hash)
            (bundle / "evidence" / "p3-actions" / "2026-12-04.json").write_text("tampered")
            with self.assertRaises(ValueError):
                verify_bundle(bundle)

    def test_reject_missing_action_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source" / "p3-actions").mkdir(parents=True)
            (root / "source" / "p3-daily-manifests").mkdir()
            (root / "source" / "p3-actions" / "2026-12-01.json").write_text(
                json.dumps({"session": "2026-12-01"}))
            (root / "source" / "p3-daily-manifests" / "2026-12-04.json").write_text(
                json.dumps({"report": {"cutoff_session": "2026-12-04"}}))
            with self.assertRaisesRegex(ValueError, "no action snapshot"):
                create_bundle(root / "source", root / "bundle")
