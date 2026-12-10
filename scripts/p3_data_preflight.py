"""Inspect passed YFinance Gold and optionally freeze an eligible P3 dataset."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import psycopg2

from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ml.preflight import (
    DEFAULT_HOLDOUT_SESSIONS, DEFAULT_LOOKBACK_SESSIONS,
    _serializable, assess_gold_rows, research_sessions,
)


def gold_rows(symbols: list[str], sessions: list[date], snapshot_at: datetime) -> list[dict]:
    query = """SELECT g.symbol,
                      (g.event_time_utc AT TIME ZONE 'America/New_York')::date AS session,
                      g.event_id, g.event_time_utc, g.as_of_time,
                      g.quality_run_id, q.finished_at AS quality_finished_at,
                      g.bar_version, g.open, g.high, g.low, g.close, g.volume
               FROM public.market_price_gold_bars g
               JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
               WHERE g.source = 'yfinance' AND g.interval = '1d'
                 AND q.status = 'passed' AND q.finished_at <= %s
                 AND g.as_of_time <= %s AND g.symbol = ANY(%s)
                 AND (g.event_time_utc AT TIME ZONE 'America/New_York')::date
                     BETWEEN %s AND %s
               ORDER BY session, g.symbol, g.event_id"""
    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as connection:
        connection.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with connection.cursor() as cursor:
            cursor.execute(query, (snapshot_at, snapshot_at, symbols, sessions[0], sessions[-1]))
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]


def write_manifest(path: Path, report: dict, rows: list[dict], *,
                   policy: str = "p3-price-only-retrospective-v1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": policy,
        "report": report,
        "rows": [
            {key: _serializable(value)
             for key, value in row.items()}
            for row in rows
        ],
    }
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                     prefix=f".{path.name}.", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff-session", required=True, type=date.fromisoformat)
    parser.add_argument("--lookback-sessions", type=int, default=DEFAULT_LOOKBACK_SESSIONS)
    parser.add_argument("--holdout-sessions", type=int, default=DEFAULT_HOLDOUT_SESSIONS)
    parser.add_argument("--snapshot-at", type=datetime.fromisoformat,
                        help="UTC timestamp with offset; defaults to current UTC")
    parser.add_argument("--manifest", type=Path,
                        help="Write a frozen manifest only when coverage passes")
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()

    snapshot_at = args.snapshot_at or datetime.now(timezone.utc)
    if snapshot_at.tzinfo is None or snapshot_at > datetime.now(timezone.utc):
        parser.error("snapshot-at must have an offset and must not be in the future")
    if args.cutoff_session > expected_eod_session(snapshot_at):
        parser.error("cutoff-session is not completed at snapshot-at")
    sessions = research_sessions(args.cutoff_session, args.lookback_sessions)
    symbols = get_ticker_list()
    rows = gold_rows(symbols, sessions, snapshot_at)
    report = assess_gold_rows(rows, symbols=symbols, sessions=sessions,
                              snapshot_at=snapshot_at,
                              holdout_sessions=args.holdout_sessions)
    print(json.dumps(report, sort_keys=True, indent=2))
    if args.manifest:
        if not report["freeze_ready"]:
            return 2
        write_manifest(args.manifest, report, rows)
    return 0 if report["data_ready"] or not args.require_ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
