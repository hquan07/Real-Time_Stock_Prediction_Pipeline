"""Off-host backup and alert delivery fail closed without touching real services."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import p3_backup_cycle, p3_s3_backup, p3_telegram_watchdog


class OffHostDeliveryTests(unittest.TestCase):
    def test_watchdog_sends_changes_and_retries_failed_delivery(self):
        with TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            sent = []
            alert = {"alerts": ["p3_collector_stale"]}
            self.assertEqual(p3_telegram_watchdog.notify_transition(
                alert, state, sender=sent.append), "delivered")
            self.assertEqual(p3_telegram_watchdog.notify_transition(
                alert, state, sender=sent.append), "unchanged")
            self.assertEqual(len(sent), 1)

            def fail(_message):
                raise RuntimeError("delivery down")

            with self.assertRaises(RuntimeError):
                p3_telegram_watchdog.notify_transition({"alerts": []}, state, sender=fail)
            self.assertEqual(json.loads(state.read_text())["alerts"], ["p3_collector_stale"])
            self.assertEqual(p3_telegram_watchdog.notify_transition(
                {"alerts": []}, state, sender=sent.append), "delivered")
            self.assertEqual(len(sent), 2)
            self.assertIn("RECOVERED", sent[-1])

    def test_watchdog_reports_invalid_status_and_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "status.json"
            state = root / "state.json"
            status.write_text("not-json")
            report = p3_telegram_watchdog.read_health(status)
            self.assertEqual(report["alerts"], ["p3_status_missing_or_invalid"])
            state.write_text("not-json")
            sent = []
            self.assertEqual(p3_telegram_watchdog.notify_transition(
                report, state, sender=sent.append), "delivered")
            self.assertIn("state_invalid", sent[0])

    def test_s3_roundtrip_checks_download_and_restored_files(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            (source / "p3-actions").mkdir(parents=True)
            (source / "p3-daily-manifests").mkdir()
            (source / "p3-actions" / "2026-12-04.json").write_text(
                json.dumps({"session": "2026-12-04"}))
            (source / "p3-daily-manifests" / "2026-12-04.json").write_text(
                json.dumps({"report": {"cutoff_session": "2026-12-04"}}))
            remote = {}

            def fake_aws(operation, *arguments, endpoint=None):
                options = dict(zip(arguments[::2], arguments[1::2]))
                if operation == "put-object":
                    remote["blob"] = Path(options["--body"]).read_bytes()
                    remote["metadata"] = dict(
                        item.split("=", 1) for item in options["--metadata"].split(","))
                    return {}
                if operation == "head-object":
                    return {"ContentLength": len(remote["blob"]), "Metadata": remote["metadata"]}
                if operation == "get-object":
                    Path(arguments[-1]).write_bytes(remote["blob"])
                    return {}
                raise AssertionError(operation)

            with patch.object(p3_s3_backup, "aws", fake_aws):
                receipt = p3_s3_backup.upload_and_drill(
                    source, bucket="research-backups", prefix="p3/evidence",
                    endpoint="https://minio.example.test")
            self.assertEqual(receipt["status"], "off_host_restore_verified")
            self.assertEqual(receipt["latest_complete_session"], "2026-12-04")
            self.assertEqual(receipt["file_count"], 2)
            self.assertEqual(remote["metadata"]["sha256"], receipt["archive_sha256"])


    def test_s3_requires_tls_for_explicit_remote_endpoint(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            p3_s3_backup.aws("head-object", endpoint="http://remote.example")

    def test_backup_cycle_skips_an_already_verified_session(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "p3-actions").mkdir(parents=True)
            (source / "p3-daily-manifests").mkdir()
            (source / "p3-actions" / "2026-12-04.json").write_text(
                json.dumps({"session": "2026-12-04"}))
            (source / "p3-daily-manifests" / "2026-12-04.json").write_text(
                json.dumps({"report": {"cutoff_session": "2026-12-04"}}))
            receipt_dir = root / "receipts"
            calls = []

            def fake_upload(*args, **kwargs):
                calls.append(1)
                return {"status": "off_host_restore_verified",
                        "latest_complete_session": "2026-12-04"}

            with patch.object(p3_backup_cycle, "upload_and_drill", fake_upload):
                first = p3_backup_cycle.run_cycle(source, receipt_dir, bucket="b",
                                                  prefix="p3", endpoint="https://remote")
                second = p3_backup_cycle.run_cycle(source, receipt_dir, bucket="b",
                                                   prefix="p3", endpoint="https://remote")
            self.assertEqual(first["status"], "off_host_restore_verified")
            self.assertEqual(second["status"], "already_verified")
            self.assertEqual(len(calls), 1)

    def test_backup_cycle_accepts_aws_s3_without_custom_endpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "p3-actions").mkdir(parents=True)
            (source / "p3-daily-manifests").mkdir()
            (source / "p3-actions" / "2026-12-04.json").write_text(
                json.dumps({"session": "2026-12-04"}))
            (source / "p3-daily-manifests" / "2026-12-04.json").write_text(
                json.dumps({"report": {"cutoff_session": "2026-12-04"}}))
            captured = []

            def fake_upload(*args, **kwargs):
                captured.append(kwargs)
                return {"status": "off_host_restore_verified",
                        "latest_complete_session": "2026-12-04"}

            with patch.object(p3_backup_cycle, "upload_and_drill", fake_upload):
                result = p3_backup_cycle.run_cycle(
                    source, root / "receipts", bucket="b", prefix="p3")
            self.assertEqual(result["status"], "off_host_restore_verified")
            self.assertIsNone(captured[0]["endpoint"])
