"""The P2 bundle must reject moving or misaligned sources before publication."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import p2_coordinated_backup as backup


class P2CoordinatedBackupTest(unittest.TestCase):
    def test_source_requires_matching_committed_offsets_and_database_batch(self):
        inventory = [{"path": "commits/12", "sha256": "abc", "bytes": 2}]
        bounds = {0: {"beginning": 0, "end": 1045},
                  1: {"beginning": 0, "end": 261}}
        db = {"last_batch": 12, "batches": 13, "staged": 0, "pending_dlq": 0}
        with patch.object(backup, "checkpoint_inventory", return_value=inventory), \
             patch.object(backup, "committed_checkpoint",
                          return_value=(12, {0: 1045, 1: 261}, 0, 0)), \
             patch.object(backup, "topic_bounds", return_value=bounds), \
             patch.object(backup, "database_state", return_value=db):
            result = backup.source_state(Path("/unused"), "unused", "market-price-v1-dev")
            self.assertEqual(result["batch_id"], 12)
            self.assertEqual(result["offsets"], {"0": 1045, "1": 261})
        with patch.object(backup, "checkpoint_inventory", return_value=inventory), \
             patch.object(backup, "committed_checkpoint",
                          return_value=(12, {0: 1044, 1: 261}, 0, 0)), \
             patch.object(backup, "topic_bounds", return_value=bounds), \
             patch.object(backup, "database_state", return_value=db):
            with self.assertRaisesRegex(ValueError, "quiet point"):
                backup.source_state(Path("/unused"), "unused", "market-price-v1-dev")

    def test_source_change_discards_staged_bundle(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "metadata").write_text("v1")
            destination = root / "backups"
            initial = {"batch_id": 0, "offsets": {"0": 1}, "database": {},
                       "topic_beginning": {"0": 0},
                       "checkpoint_files": backup.checkpoint_inventory(checkpoint)}
            changed = {**initial, "offsets": {"0": 2}}

            def fake_dump(directory):
                directory.mkdir()
                (directory / "backup-status.json").write_text(json.dumps({"restore_verified": True}))

            def fake_export(directory, *_args):
                directory.mkdir()
                return {"partitions": {"0": {"beginning": 0, "end": 1}},
                        "records_sha256": "abc"}

            with patch.object(backup, "source_state", side_effect=[initial, changed]), \
                 patch.object(backup, "registry_schema", return_value={"id": 1}), \
                 patch.object(backup, "verified_database_dump", side_effect=fake_dump), \
                 patch.object(backup, "export_topic", side_effect=fake_export):
                with self.assertRaisesRegex(ValueError, "changed"):
                    backup.run_cycle(destination, checkpoint, "unused", "unused",
                                     root / "contract", "dev", 15552000000)
            self.assertEqual([path.name for path in destination.iterdir()], [".cycle.lock"])


if __name__ == "__main__":
    unittest.main()
