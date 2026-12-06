"""Freeze one YFinance action observation after quality-approved Gold arrives."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from math import isclose, isfinite
import os
from pathlib import Path
import tempfile

import pandas as pd
import exchange_calendars as xcals
import psycopg2
import yfinance as yf

from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, load_owner_policy
from stock_pipeline.ml.preflight import research_sessions


def next_open_utc(session: date) -> datetime:
    calendar = xcals.get_calendar("XNYS")
    stamp = pd.Timestamp(session)
    if not calendar.is_session(stamp):
        raise ValueError(f"{session} is not an XNYS session")
    return calendar.session_open(calendar.next_session(stamp)).to_pydatetime()


def approved_gold(session: date, symbols: list[str]) -> dict[str, dict]:
    query = """SELECT g.symbol, g.event_id, g.quality_run_id,
                      g.open, g.high, g.low, g.close, g.volume
               FROM public.market_price_gold_bars g
               JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
               WHERE g.source = 'yfinance' AND g.interval = '1d'
                 AND q.status = 'passed'
                 AND (g.event_time_utc AT TIME ZONE 'America/New_York')::date = %s
                 AND g.symbol = ANY(%s)"""
    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as conn:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with conn.cursor() as cursor:
            cursor.execute(query, (session, symbols))
            rows = cursor.fetchall()
    if len(rows) != len(symbols) or {row[0] for row in rows} != set(symbols):
        raise ValueError("Quality-approved Gold universe is incomplete or duplicated")
    return {
        row[0]: {
            "event_id": row[1].strip(), "quality_run_id": row[2],
            "open": float(row[3]), "high": float(row[4]),
            "low": float(row[5]), "close": float(row[6]),
            "volume": int(row[7]),
        } for row in rows
    }


def provider_action(symbol: str, session: date) -> dict:
    history = yf.Ticker(symbol).history(
        start=session.isoformat(), end=(session + timedelta(days=1)).isoformat(),
        interval="1d", auto_adjust=False, actions=True,
    )
    matches = []
    for index, bar in history.iterrows():
        stamp = pd.Timestamp(index)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("America/New_York")
        if stamp.tz_convert("America/New_York").date() == session:
            matches.append(bar)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one action-aware YFinance bar for {symbol}")
    bar = matches[0]
    if not {"Dividends", "Stock Splits"}.issubset(bar.index):
        raise ValueError(f"YFinance action fields are missing for {symbol}")
    dividend = float(bar["Dividends"])
    split = float(bar["Stock Splits"])
    if not isfinite(dividend) or not isfinite(split) or dividend < 0 or split < 0:
        raise ValueError(f"Invalid YFinance corporate action for {symbol}")
    return {
        "dividend": dividend, "split_ratio": split,
        "open": float(bar["Open"]), "high": float(bar["High"]),
        "low": float(bar["Low"]), "close": float(bar["Close"]),
        "volume": int(bar["Volume"]),
    }


def write_once(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False,
        encoding="utf-8",
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_session(session: date, output_dir: Path) -> dict:
    now = datetime.now(timezone.utc)
    research_sessions(session, 2)  # Reject non-XNYS sessions.
    if session > expected_eod_session(now):
        raise ValueError("Session is not yet completed")
    cutoff = next_open_utc(session)
    if now >= cutoff:
        raise ValueError("Action observation is past the next XNYS open")
    symbols = get_ticker_list()
    gold = approved_gold(session, symbols)
    rows = []
    for symbol in symbols:
        action = provider_action(symbol, session)
        if any(not isclose(
            action[column], gold[symbol][column], rel_tol=1e-6, abs_tol=1e-8,
        ) for column in ("open", "high", "low", "close")) or (
            action["volume"] != gold[symbol]["volume"]
        ):
            raise ValueError(f"Action-aware YFinance bar differs from Gold for {symbol}")
        rows.append({
            "symbol": symbol, "event_id": gold[symbol]["event_id"],
            "quality_run_id": gold[symbol]["quality_run_id"],
            "dividend": action["dividend"], "split_ratio": action["split_ratio"],
            "bar_match_verified": True,
        })
    observed_at = datetime.now(timezone.utc)
    if observed_at >= cutoff:
        raise ValueError("Action observation crossed the next XNYS open")
    policy = load_owner_policy()
    destination = output_dir / f"{session.isoformat()}.json"
    write_once(destination, {
        "schema": ACTION_SCHEMA, "policy_version": policy["version"],
        "session": session.isoformat(), "observed_at": observed_at.isoformat(),
        "source": "yfinance", "source_library_version": yf.__version__,
        "rows": rows,
    })
    return {
        "path": str(destination), "session": session.isoformat(),
        "symbols": len(rows), "observed_at": observed_at,
        "action_symbols": sum(bool(row["dividend"] or row["split_ratio"]) for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=date.fromisoformat, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = capture_session(args.session, args.output_dir)
    print(json.dumps({**result, "observed_at": result["observed_at"].isoformat()},
                     sort_keys=True))


if __name__ == "__main__":
    main()
