"""XNYS EOD session selection and quality/materialization gates."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timezone
import time
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
import psycopg2

from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session


NEW_YORK = ZoneInfo("America/New_York")


def session_from_interval_end(interval_end: datetime) -> date:
    """The 01:00 UTC Tue-Sat DAG run targets the prior NY calendar day."""
    if interval_end.tzinfo is None:
        raise ValueError("Airflow data_interval_end must be timezone-aware")
    return interval_end.astimezone(NEW_YORK).date()


def require_completed_session(session: date, *, now: datetime | None = None) -> None:
    calendar = xcals.get_calendar("XNYS")
    if not calendar.is_session(pd.Timestamp(session)):
        raise ValueError(f"{session} is not an XNYS trading session")
    now = now or datetime.now(timezone.utc)
    if session > expected_eod_session(now):
        raise ValueError(f"{session} is not a completed XNYS session")


def approved_symbols(session: date, tickers: list[str], *,
                     materialized: bool = False) -> set[str]:
    """Only passed YFinance Gold (or its P2 sink) can satisfy a DAG gate."""
    if not tickers:
        raise ValueError("Ticker universe is empty")
    table = "market_price_stream_bars" if materialized else "market_price_gold_bars"
    query = f"""SELECT DISTINCT g.symbol FROM public.{table} g
                JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
                WHERE g.source = 'yfinance' AND q.status = 'passed'
                  AND (g.event_time_utc AT TIME ZONE 'America/New_York')::date = %s
                  AND g.symbol = ANY(%s)"""
    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (session, tickers))
            return {row[0] for row in cursor.fetchall()}


def wait_for_quality(run_id: str, expected_records: int, *,
                     timeout_seconds: int = 600, poll_seconds: int = 5) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """SELECT status, processed_records, accepted_records,
                              duplicate_records, rejected_records
                       FROM public.data_quality_runs WHERE run_id = %s""",
                    (run_id,),
                )
                row = cursor.fetchone()
        if row is not None:
            status, processed, accepted, duplicates, rejected = row
            if status == "failed":
                raise RuntimeError(f"Quality run {run_id} failed with {rejected} rejected records")
            if status == "passed":
                if processed != expected_records or accepted + duplicates != expected_records:
                    raise RuntimeError(f"Quality run {run_id} has inconsistent counts")
                return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Quality run {run_id} did not complete within {timeout_seconds}s")
        time.sleep(poll_seconds)


def wait_for_materialization(session: date, tickers: list[str], *,
                             timeout_seconds: int = 600, poll_seconds: int = 5) -> None:
    wanted = set(tickers)
    deadline = time.monotonic() + timeout_seconds
    while True:
        if approved_symbols(session, tickers, materialized=True) == wanted:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"P2 materialization did not complete for {session}")
        time.sleep(poll_seconds)
