"""Collect one timely EOD Gold session and its immutable action observation."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

import exchange_calendars as xcals
import pandas as pd
import psycopg2

from scripts.p3_capture_actions import approved_gold, capture_session, next_open_utc
from scripts.p3_data_preflight import gold_rows, write_manifest
from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ingestion.market_price.publish_yfinance import publish_latest
from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, audit_action_snapshots, load_owner_policy
from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.preflight import DEFAULT_LOOKBACK_SESSIONS, assess_gold_rows, research_sessions
from stock_pipeline.ml.research_dataset import load_manifest


def publish_status(path: Path, payload: dict) -> None:
    """Replace only the mutable health snapshot; frozen evidence stays create-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def wait_for_quality(run_id: str, expected: int, *, timeout: int = 600) -> None:
    deadline = time.monotonic() + timeout
    while True:
        with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """SELECT status, processed_records, accepted_records,
                              duplicate_records, rejected_records
                       FROM public.data_quality_runs WHERE run_id = %s""",
                    (run_id,),
                )
                row = cursor.fetchone()
        if row:
            status, processed, accepted, duplicates, rejected = row
            if status == "failed":
                raise RuntimeError(f"EOD quality failed: {rejected} rejected records")
            if status == "passed":
                if processed != expected or accepted + duplicates != expected:
                    raise RuntimeError("EOD quality counts are inconsistent")
                return
        if time.monotonic() >= deadline:
            raise TimeoutError("EOD quality did not finish before timeout")
        time.sleep(5)


def verify_existing(path: Path, session, gold: dict, cutoff: datetime) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    policy = load_owner_policy()
    if (payload.get("schema") != ACTION_SCHEMA
            or payload.get("policy_version") != policy["version"]
            or payload.get("session") != session.isoformat()
            or payload.get("source") != "yfinance"
            or not payload.get("source_library_version")):
        raise ValueError("Existing action snapshot contract does not match")
    stamp = datetime.fromisoformat(payload["observed_at"])
    if stamp.tzinfo is None or stamp >= cutoff:
        raise ValueError("Existing action snapshot was not observed before next open")
    rows = payload.get("rows", [])
    if len(rows) != len(gold) or {row.get("symbol") for row in rows} != set(gold):
        raise ValueError("Existing action snapshot universe does not match Gold")
    for row in rows:
        source = gold[row["symbol"]]
        if (row.get("event_id") != source["event_id"]
                or row.get("quality_run_id") != source["quality_run_id"]
                or row.get("bar_match_verified") is not True):
            raise ValueError("Existing action snapshot lineage does not match Gold")
    return {"session": session.isoformat(), "status": "already_captured",
            "symbols": len(rows), "snapshot": str(path)}


def collect_once(output_dir: Path, *, allow_publish: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    session = expected_eod_session(now)
    symbols = get_ticker_list()
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("Research universe is empty or duplicated")
    calendar = xcals.get_calendar("XNYS")
    previous = calendar.previous_session(pd.Timestamp(session)).date()
    approved_gold(previous, symbols)  # Never publish across a missing Gold session.
    snapshot = output_dir / f"{session.isoformat()}.json"
    try:
        gold = approved_gold(session, symbols)
    except ValueError:
        if not allow_publish:
            return {"session": session.isoformat(), "status": "awaiting_gold", "symbols": 0}
        if snapshot.exists():
            raise ValueError("Action snapshot exists but Gold is incomplete")
        if now >= next_open_utc(session):
            raise ValueError("EOD Gold missed the next-open collection cutoff")
        run_id, published = publish_latest(symbols)
        if published != len(symbols):
            raise RuntimeError("EOD publisher did not deliver the full universe")
        wait_for_quality(run_id, len(symbols))
        gold = approved_gold(session, symbols)
    if snapshot.exists():
        return verify_existing(snapshot, session, gold, next_open_utc(session))
    result = capture_session(session, output_dir)
    return {"session": session.isoformat(), "status": "captured",
            "symbols": result["symbols"], "snapshot": result["path"]}


def freeze_daily_manifest(session: date, directory: Path, actions_dir: Path) -> dict:
    destination = directory / f"{session.isoformat()}.json"
    if not destination.exists():
        sessions = research_sessions(session, DEFAULT_LOOKBACK_SESSIONS)
        symbols = get_ticker_list()
        now = datetime.now(timezone.utc)
        rows = gold_rows(symbols, sessions, now)
        report = assess_gold_rows(rows, sessions=sessions, symbols=symbols, snapshot_at=now)
        if not report["freeze_ready"]:
            raise ValueError(f"Gold coverage failed for the daily manifest ending {session}")
        try:
            write_manifest(destination, report, rows)
        except FileExistsError:
            pass  # A concurrent invocation may have frozen this exact session.
    report, frame = load_manifest(destination)
    if report["cutoff_session"] != session.isoformat():
        raise ValueError("Daily manifest does not match its collection session")
    symbols = report["symbols"]
    required = load_owner_policy()["quality"]["minimum_contiguous_point_in_time_sessions"]
    pit = audit_next_open_availability(frame, symbols=symbols, required_sessions=required)
    actions = audit_action_snapshots(
        frame, directory=actions_dir, symbols=symbols, required_sessions=required,
        snapshot_at=report["snapshot_at"],
    )
    return {
        "manifest": str(destination), "required_sessions": required,
        "contiguous_point_in_time_sessions": min(
            item["latest_contiguous_eligible_sessions"] for item in pit["per_symbol"].values()
        ),
        "contiguous_action_observed_sessions": min(
            item["latest_contiguous_action_observed_sessions"] for item in actions["per_symbol"].values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--evidence-only", action="store_true",
                        help="Wait for Airflow Gold instead of publishing EOD bars")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.interval_seconds < 60:
        parser.error("interval-seconds must be at least 60")
    while True:
        try:
            result = collect_once(args.output_dir, allow_publish=not args.evidence_only)
            if args.manifest_dir and result["status"] != "awaiting_gold":
                result.update(freeze_daily_manifest(
                    date.fromisoformat(result["session"]), args.manifest_dir, args.output_dir,
                ))
            result["observed_at"] = datetime.now(timezone.utc).isoformat()
            if args.status_file:
                publish_status(args.status_file, result)
            print(json.dumps(result, sort_keys=True), flush=True)
        except Exception as error:
            if not args.loop:
                raise
            result = {"status": "failed", "error": str(error),
                      "observed_at": datetime.now(timezone.utc).isoformat()}
            if args.status_file:
                try:
                    publish_status(args.status_file, result)
                except OSError as status_error:
                    result["status_write_error"] = str(status_error)
            print(json.dumps(result, sort_keys=True), flush=True)
        if not args.loop:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
