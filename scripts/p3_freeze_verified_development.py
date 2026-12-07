"""Freeze the predeclared future P3 development cohort once its EOD closes."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from scripts.p3_data_preflight import gold_rows, write_manifest
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ml.preflight import assess_gold_rows
from stock_pipeline.ml.research_dataset import FUTURE_MANIFEST_POLICY


PROTOCOL_PATH = (Path(__file__).resolve().parents[1] / "packages/pipeline/src/"
                 "stock_pipeline/ml/p3_future_development_protocol.json")


def fixed_sessions(protocol: dict) -> list[date]:
    first = date.fromisoformat(protocol["first_session"])
    last = date.fromisoformat(protocol["last_development_session"])
    holdout = date.fromisoformat(protocol["holdout_first_session"])
    calendar = xcals.get_calendar("XNYS")
    sessions = [day.date() for day in calendar.sessions_in_range(first, last)]
    if (not sessions or sessions[0] != first or sessions[-1] != last
            or calendar.next_session(pd.Timestamp(last)).date() != holdout
            or len(sessions) != 42):
        raise ValueError("Fixed development dates differ from XNYS calendar")
    return sessions


def freeze_manifest(path: Path, *, snapshot_at: datetime) -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    sessions = fixed_sessions(protocol)
    if snapshot_at.tzinfo is None or snapshot_at > datetime.now(timezone.utc):
        raise ValueError("Snapshot must be a past timezone-aware timestamp")
    if expected_eod_session(snapshot_at) < sessions[-1]:
        raise ValueError("Development cohort has not completed EOD collection")
    symbols = get_ticker_list()
    rows = gold_rows(symbols, sessions, snapshot_at)
    report = assess_gold_rows(rows, symbols=symbols, sessions=sessions,
                              snapshot_at=snapshot_at, holdout_sessions=1)
    if not report["freeze_ready"]:
        raise ValueError("Fixed development Gold coverage is incomplete")
    report["holdout_first_session"] = protocol["holdout_first_session"]
    report["holdout_sessions"] = 0
    report["holdout_sessions_planned"] = protocol["planned_holdout_sessions"]
    report["verified_development_protocol"] = protocol["version"]
    write_manifest(path, report, rows, policy=FUTURE_MANIFEST_POLICY)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--snapshot-at", type=datetime.fromisoformat)
    args = parser.parse_args()
    report = freeze_manifest(args.manifest,
                             snapshot_at=args.snapshot_at or datetime.now(timezone.utc))
    print(json.dumps({"manifest": str(args.manifest),
                      "fingerprint_sha256": report["fingerprint_sha256"],
                      "holdout_first_session": report["holdout_first_session"],
                      "status": "frozen_future_development"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
