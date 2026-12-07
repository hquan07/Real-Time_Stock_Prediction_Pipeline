"""Check the live P3 EOD evidence collector without changing frozen evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from stock_pipeline.ingestion.market_price.freshness import expected_eod_session


def assess_status(payload: dict, *, now: datetime, evidence_root: Path,
                  max_age: timedelta = timedelta(minutes=35),
                  gold_wait: timedelta = timedelta(hours=2)) -> dict:
    """Alert on a stale collector, failed capture or overdue session evidence."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(timezone.utc)
    expected = expected_eod_session(now)
    alerts: list[str] = []
    try:
        observed_at = datetime.fromisoformat(payload["observed_at"])
        if observed_at.tzinfo is None:
            raise ValueError("collector timestamp has no timezone")
        age = now - observed_at.astimezone(timezone.utc)
        if age < timedelta(0) or age > max_age:
            alerts.append("p3_collector_stale")
    except (KeyError, TypeError, ValueError):
        alerts.append("p3_collector_timestamp_invalid")
    if payload.get("session") != expected.isoformat():
        alerts.append("p3_session_mismatch")

    status = payload.get("status")
    if status == "failed":
        alerts.append("p3_collection_failed")
    elif status == "awaiting_gold":
        # Airflow's EOD schedule is 01:00 UTC after each XNYS session.
        due = datetime.combine(expected + timedelta(days=1), time(1), timezone.utc)
        calendar = xcals.get_calendar("XNYS")
        next_open = calendar.session_open(
            calendar.next_session(pd.Timestamp(expected))
        ).to_pydatetime()
        if now >= next_open:
            alerts.append("p3_evidence_deadline_missed")
        elif now >= due + gold_wait:
            alerts.append("p3_gold_or_action_overdue")
    elif status in {"captured", "already_captured"}:
        root = evidence_root.resolve()
        for key in ("snapshot", "manifest"):
            value = payload.get(key)
            if not isinstance(value, str):
                alerts.append(f"p3_{key}_missing")
                continue
            path = Path(value).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
                alerts.append(f"p3_{key}_missing")
        for key in ("contiguous_point_in_time_sessions",
                    "contiguous_action_observed_sessions"):
            if type(payload.get(key)) is not int or payload[key] < 1:
                alerts.append("p3_contiguous_evidence_missing")
                break
    else:
        alerts.append("p3_collector_status_invalid")
    return {
        "checked_at": now.isoformat(), "expected_session": expected.isoformat(),
        "observed_session": payload.get("session"), "collector_status": status,
        "contiguous_point_in_time_sessions": payload.get("contiguous_point_in_time_sessions", 0),
        "contiguous_action_observed_sessions": payload.get("contiguous_action_observed_sessions", 0),
        "alerts": alerts, "status": "alert" if alerts else "ok",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-file", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = json.loads(args.status_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(json.dumps({"status": "alert", "alerts": ["p3_status_missing_or_invalid"],
                          "error": str(error)}, sort_keys=True))
        return 2
    report = assess_status(payload, now=datetime.now(timezone.utc),
                           evidence_root=args.status_file.parent)
    print(json.dumps(report, sort_keys=True))
    return 2 if report["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
