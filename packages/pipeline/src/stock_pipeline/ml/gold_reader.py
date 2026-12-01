"""Passed, availability-cutoff P1 Gold reader for P3 inference."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


GOLD_HISTORY_SQL = """
WITH eligible AS (
    SELECT g.symbol AS ticker,
           (g.event_time_utc AT TIME ZONE 'America/New_York')::date AS session,
           g.open, g.high, g.low, g.close, g.volume,
           g.as_of_time, g.event_id, g.quality_run_id,
           ROW_NUMBER() OVER (
               PARTITION BY g.symbol,
                   (g.event_time_utc AT TIME ZONE 'America/New_York')::date
               ORDER BY g.bar_version DESC, g.as_of_time DESC, g.event_id DESC
           ) AS row_number
    FROM public.market_price_gold_bars g
    JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
    WHERE g.source = 'yfinance' AND g.interval = '1d'
      AND q.status = 'passed' AND q.finished_at <= :availability_cutoff
      AND g.as_of_time <= :availability_cutoff
      AND (g.event_time_utc AT TIME ZONE 'America/New_York')::date
          BETWEEN :first_session AND :as_of_session
      AND (:symbols_absent OR g.symbol = ANY(:symbols))
)
SELECT ticker, session, open, high, low, close, volume,
       as_of_time, event_id, quality_run_id
FROM eligible WHERE row_number = 1
ORDER BY ticker, session
"""


def load_gold_history(
    *, as_of_session: str, availability_cutoff: datetime,
    symbols: list[str] | None = None, lookback_days: int = 180,
) -> pd.DataFrame:
    """Read only quality-passed bars available at the explicit cutoff."""
    if availability_cutoff.tzinfo is None:
        raise ValueError("Availability cutoff must include a timezone")
    cutoff = availability_cutoff.astimezone(timezone.utc)
    session = pd.Timestamp(as_of_session)
    if session.tzinfo is not None or lookback_days < 30:
        raise ValueError("Invalid as-of session or lookback")
    if session.date() > cutoff.date():
        raise ValueError("As-of session is after availability cutoff")
    if symbols is not None and not symbols:
        raise ValueError("Explicit symbol list cannot be empty")
    from sqlalchemy import text
    from stock_pipeline.db.db_connection import get_session

    params = {
        "availability_cutoff": cutoff,
        "as_of_session": session.date(),
        "first_session": (session - pd.Timedelta(days=lookback_days)).date(),
        "symbols_absent": symbols is None,
        "symbols": symbols or [],
    }
    with get_session() as db_session:
        result = db_session.execute(text(GOLD_HISTORY_SQL), params)
        rows = result.fetchall()
        columns = result.keys()
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        raise ValueError("No quality-passed Gold bars at availability cutoff")
    frame = frame.rename(columns={"session": "date"})
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
    if (frame["as_of_time"] > cutoff).any() or frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Gold availability or uniqueness invariant failed")
    if symbols is not None and set(frame["ticker"]) != set(symbols):
        raise ValueError("Requested symbol missing from Gold")
    return frame
