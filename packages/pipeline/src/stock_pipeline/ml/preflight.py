"""Read-only P3 research dataset inventory and reproducible snapshot manifest."""

from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
import json

import exchange_calendars as xcals
import pandas as pd


DEFAULT_LOOKBACK_SESSIONS = 252
DEFAULT_HOLDOUT_SESSIONS = 30


def _serializable(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def research_sessions(cutoff: date, lookback: int) -> list[date]:
    """Return the exact trailing XNYS sessions ending at the named cutoff."""
    if lookback < 2:
        raise ValueError("lookback must include at least two sessions")
    calendar = xcals.get_calendar("XNYS")
    end = pd.Timestamp(cutoff)
    if not calendar.is_session(end):
        raise ValueError(f"{cutoff} is not an XNYS session")
    start = end - pd.Timedelta(days=lookback * 3)
    sessions = calendar.sessions_in_range(start, end)
    if len(sessions) < lookback:
        raise ValueError("XNYS calendar does not cover the requested window")
    return [session.date() for session in sessions[-lookback:]]


def assess_gold_rows(
    rows: list[dict], *, symbols: list[str], sessions: list[date],
    snapshot_at: datetime, holdout_sessions: int = DEFAULT_HOLDOUT_SESSIONS,
) -> dict:
    """Check complete per-symbol coverage and preserve a content fingerprint."""
    if snapshot_at.tzinfo is None:
        raise ValueError("snapshot_at must be timezone-aware")
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError("sessions must be a sorted, nonempty unique list")
    if holdout_sessions < 1 or holdout_sessions >= len(sessions):
        raise ValueError("holdout must be shorter than the research window")
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("symbols must be nonempty and unique")

    wanted = set(sessions)
    seen: dict[str, set[date]] = {symbol: set() for symbol in symbols}
    duplicate_sessions: dict[str, int] = {symbol: 0 for symbol in symbols}
    invalid_availability = 0
    eligible_rows = []
    for row in rows:
        symbol = row["symbol"]
        session = row["session"]
        if symbol not in seen or session not in wanted:
            raise ValueError("Gold query returned an unexpected symbol or session")
        if row["as_of_time"] > snapshot_at:
            raise ValueError("Gold query returned a row after the snapshot cutoff")
        if row["as_of_time"] < row["quality_finished_at"]:
            invalid_availability += 1
        if session in seen[symbol]:
            duplicate_sessions[symbol] += 1
        seen[symbol].add(session)
        eligible_rows.append({
            key: _serializable(value)
            for key, value in row.items()
        })

    eligible_rows.sort(key=lambda row: (row["session"], row["symbol"], row["event_id"]))
    canonical = json.dumps(eligible_rows, sort_keys=True, separators=(",", ":"), default=str)
    coverage = {}
    for symbol in symbols:
        missing = sorted(wanted - seen[symbol])
        coverage[symbol] = {
            "present_sessions": len(seen[symbol]),
            "missing_sessions": len(missing),
            "first_missing_sessions": [value.isoformat() for value in missing[:12]],
            "duplicate_sessions": duplicate_sessions[symbol],
        }
    ready = (
        all(item["missing_sessions"] == 0 and item["duplicate_sessions"] == 0
            for item in coverage.values())
        and invalid_availability == 0
    )
    return {
        "source": "yfinance", "interval": "1d", "research_only": True,
        "availability_mode": "retrieval_and_quality_approval_time",
        "cutoff_session": sessions[-1].isoformat(),
        "first_session": sessions[0].isoformat(),
        "snapshot_at": snapshot_at.astimezone(timezone.utc).isoformat(),
        "lookback_sessions": len(sessions),
        "holdout_first_session": sessions[-holdout_sessions].isoformat(),
        "holdout_sessions": holdout_sessions,
        "symbols": symbols,
        "rows": len(eligible_rows),
        "fingerprint_sha256": sha256(canonical.encode("utf-8")).hexdigest(),
        "invalid_availability_rows": invalid_availability,
        "coverage": coverage,
        "data_ready": ready,
        "freeze_ready": ready,
        "promotion_ready": False,
    }
