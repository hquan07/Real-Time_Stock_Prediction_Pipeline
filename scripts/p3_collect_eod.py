"""Collect one timely EOD Gold session and its immutable action observation."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import exchange_calendars as xcals
import pandas as pd
import psycopg2

from scripts.p3_capture_actions import approved_gold, capture_session, next_open_utc
from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ingestion.market_price.publish_yfinance import publish_latest
from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, load_owner_policy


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


def collect_once(output_dir: Path) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.interval_seconds < 60:
        parser.error("interval-seconds must be at least 60")
    while True:
        try:
            print(json.dumps(collect_once(args.output_dir), sort_keys=True), flush=True)
        except Exception as error:
            if not args.loop:
                raise
            print(json.dumps({"status": "failed", "error": str(error),
                              "observed_at": datetime.now(timezone.utc).isoformat()},
                             sort_keys=True), flush=True)
        if not args.loop:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
