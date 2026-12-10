"""The verified P3 cohort is declared before its first label exists."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.p3_freeze_verified_development import (
    PROTOCOL_PATH, fixed_sessions, freeze_manifest,
)
from stock_pipeline.ml.research_dataset import load_manifest


class FutureDevelopmentProtocolTests(unittest.TestCase):
    def test_fixed_future_calendar_and_premature_freeze(self):
        protocol = json.loads(PROTOCOL_PATH.read_text())
        sessions = fixed_sessions(protocol)
        self.assertEqual(len(sessions), 42)
        self.assertEqual(sessions[0].isoformat(), "2026-12-07")
        self.assertEqual(sessions[-1].isoformat(), "2027-02-05")
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "future.json"
            with self.assertRaisesRegex(ValueError, "not completed"):
                freeze_manifest(destination, snapshot_at=datetime(
                    2026, 12, 7, 7, 0, tzinfo=timezone.utc))
            self.assertFalse(destination.exists())

    def test_future_manifest_cannot_move_registered_boundary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "future.json"
            path.write_text(json.dumps({
                "policy": "p3-price-only-future-development-v1",
                "report": {"verified_development_protocol":
                           "p3-fixed-verified-development-20261207-v1",
                           "first_session": "2026-12-07",
                           "cutoff_session": "2027-02-05",
                           "holdout_first_session": "2027-02-09",
                           "holdout_sessions_planned": 30,
                           "holdout_sessions": 0,
                           "lookback_sessions": 42},
                "rows": [],
            }))
            with self.assertRaisesRegex(ValueError, "fixed protocol"):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
