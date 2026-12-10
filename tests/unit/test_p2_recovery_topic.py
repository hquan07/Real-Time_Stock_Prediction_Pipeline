"""Recovery export must reject corrupt records and offset gaps before import."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.p2_recovery_topic import SCHEMA, TOPIC, digest, verify_export


class P2RecoveryTopicTest(unittest.TestCase):
    def test_export_verifies_checksums_and_contiguous_partition_offsets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            encoded = base64.b64encode(b"bar").decode()
            records.write_text("".join(json.dumps({
                "partition": 0, "offset": offset, "timestamp_ms": 0,
                "key": None, "value": encoded, "headers": [],
            }) + "\n" for offset in (0, 1)))
            manifest = {
                "schema": SCHEMA, "topic": TOPIC, "retention_ms": 604800000,
                "partitions": {"0": {"beginning": 0, "end": 2}},
                "record_count": 2, "records_sha256": digest(records),
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(len(verify_export(root)[1]), 2)
            records.write_text(records.read_text().replace('"offset": 1', '"offset": 2'))
            manifest["records_sha256"] = digest(records)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "gap"):
                verify_export(root)
            records.write_text(records.read_text() + "corrupt\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_export(root)

    def test_retained_suffix_starts_at_nonzero_offset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            records.write_text(json.dumps({
                "partition": 0, "offset": 3, "timestamp_ms": 0,
                "key": None, "value": base64.b64encode(b"bar").decode(),
                "headers": [],
            }) + "\n")
            (root / "manifest.json").write_text(json.dumps({
                "schema": SCHEMA, "topic": TOPIC, "retention_ms": 15552000000,
                "partitions": {"0": {"beginning": 3, "end": 4}},
                "record_count": 1, "records_sha256": digest(records),
            }))
            self.assertEqual(verify_export(root)[1][0]["offset"], 3)


if __name__ == "__main__":
    unittest.main()
