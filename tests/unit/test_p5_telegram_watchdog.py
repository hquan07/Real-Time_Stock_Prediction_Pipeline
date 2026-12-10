"""P2/P5 notifier routes actionable alerts and suppresses repeat messages."""

from datetime import datetime, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.p3_telegram_watchdog import notify_transition
from scripts.p5_backup_capacity import SCHEMA, write_status
from scripts.p5_telegram_watchdog import current_alerts, health, HEALTH_SCHEMA, p2_backup_alerts


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class P5TelegramWatchdogTest(unittest.TestCase):
    def test_critical_operations_and_capacity_are_delivered_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            token = root / "token"
            token.write_text("test-only")
            capacity = root / "capacity.json"
            now = datetime.now(timezone.utc)
            write_status(capacity, {"schema": SCHEMA, "checked_at": now.isoformat(),
                                    "status": "alert", "alerts": ["database_backup_disk_low"]})
            response = {"alerts": [
                {"code": "model_release_pending", "severity": "warning"},
                {"code": "consumer_lag", "severity": "critical"},
            ]}
            with patch("scripts.p5_telegram_watchdog.urlopen",
                       return_value=Response(json.dumps(response).encode())):
                alerts = current_alerts("http://test/operations", token, capacity, now=now)
            self.assertEqual(alerts, ["consumer_lag", "database_backup_disk_low"])
            messages = []
            state = root / "state.json"
            self.assertEqual(notify_transition({"alerts": alerts}, state,
                label="P2/P5 OPS", sender=messages.append), "delivered")
            self.assertEqual(notify_transition({"alerts": alerts}, state,
                label="P2/P5 OPS", sender=messages.append), "unchanged")
            self.assertEqual(len(messages), 1)
            self.assertIn("consumer_lag", messages[0])
            self.assertIn("database_backup_disk_low", messages[0])

    def test_missing_operations_and_stale_health_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.p5_telegram_watchdog.urlopen", side_effect=OSError):
                alerts = current_alerts("http://test/operations", root / "missing-token",
                                        root / "missing-capacity", now=datetime.now(timezone.utc))
            self.assertEqual(alerts, ["backup_capacity_monitor_stale", "p5_operations_unavailable"])
            path = root / "health.json"
            write_status(path, {"schema": HEALTH_SCHEMA,
                                "checked_at": "2020-01-01T00:00:00+00:00",
                                "status": "unchanged", "alerts": []})
            self.assertEqual(health(path, now=datetime.now(timezone.utc))["status"], "alert")

    def test_missing_p2_backup_routes_a_single_alert(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            now = datetime.now(timezone.utc)
            status = root / "p2-backup-status.json"
            self.assertEqual(p2_backup_alerts(status, now=now), ["p2_backup_unverified"])
            write_status(status, {"schema": "p2-coordinated-backup-v1",
                                  "status": "verified", "checked_at": now.isoformat()})
            self.assertEqual(p2_backup_alerts(status, now=now), [])


if __name__ == "__main__":
    unittest.main()
