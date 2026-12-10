"""Export an audited YFinance EOD CSV for the P1 historical replay path."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import pandas as pd
import yfinance as yf

from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.contract import check_event, make_event
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session
from stock_pipeline.ml.preflight import DEFAULT_LOOKBACK_SESSIONS, research_sessions


FIELDS = ("symbol", "event_time_utc", "interval", "open", "high", "low", "close", "volume")


def fetch_rows(symbols: list[str], sessions: list[date], *, now: datetime) -> list[dict]:
    expected = set(sessions)
    start = sessions[0].isoformat()
    end = (sessions[-1] + timedelta(days=1)).isoformat()
    rows = []
    for symbol in symbols:
        history = yf.Ticker(symbol).history(
            start=start, end=end, interval="1d", auto_adjust=False, actions=False,
        )
        if history.empty:
            raise ValueError(f"YFinance returned no historical bars for {symbol}")
        found: dict[date, dict] = {}
        for index, bar in history.iterrows():
            timestamp = pd.Timestamp(index)
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("America/New_York")
            session = timestamp.tz_convert("America/New_York").date()
            if session not in expected:
                continue
            if session in found:
                raise ValueError(f"Duplicate YFinance session {symbol} {session}")
            event_time = timestamp.tz_convert("UTC")
            row = {
                "symbol": symbol, "event_time_utc": event_time.isoformat(),
                "interval": "1d", "open": float(bar["Open"]),
                "high": float(bar["High"]), "low": float(bar["Low"]),
                "close": float(bar["Close"]), "volume": int(bar["Volume"]),
            }
            event = make_event(
                source="yfinance", symbol=symbol,
                event_time_ms=int(event_time.timestamp() * 1000),
                interval="1d", open_price=row["open"], high=row["high"],
                low=row["low"], close=row["close"], volume=row["volume"],
                ingested_at_ms=int(now.timestamp() * 1000),
            )
            failures = check_event(event, now_ms=int(now.timestamp() * 1000),
                                   allow_historical=True)
            if failures:
                raise ValueError(f"Invalid YFinance bar {symbol} {session}: {failures}")
            found[session] = row
        missing = sorted(expected - set(found))
        if missing:
            raise ValueError(f"Missing {len(missing)} YFinance sessions for {symbol}: {missing[:5]}")
        rows.extend(found[session] for session in sessions)
    return sorted(rows, key=lambda row: (row["event_time_utc"], row["symbol"]))


def write_export(destination: Path, rows: list[dict], *, metadata: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = destination.with_suffix(destination.suffix + ".metadata.json")
    if destination.exists() or metadata_path.exists():
        raise FileExistsError("Export or metadata already exists; choose a new path")
    with tempfile.NamedTemporaryFile("w", dir=destination.parent, delete=False,
                                     prefix=f".{destination.name}.", newline="",
                                     encoding="utf-8") as stream:
        temporary_csv = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {**metadata, "rows": len(rows),
                "csv_sha256": sha256(temporary_csv.read_bytes()).hexdigest()}
    with tempfile.NamedTemporaryFile("w", dir=destination.parent, delete=False,
                                     prefix=f".{metadata_path.name}.", encoding="utf-8") as stream:
        temporary_metadata = Path(stream.name)
        json.dump(metadata, stream, sort_keys=True, indent=2)
        stream.write("\n")
    try:
        os.link(temporary_csv, destination)
        try:
            os.link(temporary_metadata, metadata_path)
        except Exception:
            destination.unlink()
            raise
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff-session", required=True, type=date.fromisoformat)
    parser.add_argument("--lookback-sessions", type=int, default=DEFAULT_LOOKBACK_SESSIONS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.cutoff_session > expected_eod_session(now):
        parser.error("cutoff-session is not completed")
    sessions = research_sessions(args.cutoff_session, args.lookback_sessions)
    symbols = get_ticker_list()
    if len(symbols) != len(set(symbols)):
        parser.error("ticker universe contains duplicates")
    rows = fetch_rows(symbols, sessions, now=now)
    write_export(args.output, rows, metadata={
        "source": "yfinance", "source_library_version": yf.__version__,
        "retrieved_at": now.isoformat(), "first_session": sessions[0].isoformat(),
        "cutoff_session": sessions[-1].isoformat(), "lookback_sessions": len(sessions),
        "symbols": symbols, "auto_adjust": False, "actions": False,
        "research_only": True,
    })
    print(json.dumps({"path": str(args.output), "rows": len(rows),
                      "metadata": str(args.output.with_suffix(args.output.suffix + ".metadata.json"))}))


if __name__ == "__main__":
    main()
