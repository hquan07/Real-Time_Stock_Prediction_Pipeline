"""Audit whether EOD Gold bars were usable before the next XNYS open."""

from __future__ import annotations

import pandas as pd
import exchange_calendars as xcals


def xnys_timeline(dates) -> tuple[pd.DatetimeIndex, dict]:
    dates = pd.DatetimeIndex(dates).unique().sort_values()
    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(dates[0].date(), dates[-1].date()).tz_localize("UTC")
    if not dates.isin(sessions).all():
        raise ValueError("Gold contains a non-XNYS session")
    opens = {session: calendar.session_open(calendar.next_session(session.date()))
             for session in sessions}
    return sessions, opens


def contiguous_suffix(flags) -> int:
    count = 0
    for flag in reversed(flags):
        if not flag:
            break
        count += 1
    return count


def audit_next_open_availability(
    frame: pd.DataFrame, *, symbols: list[str], required_sessions: int = 30,
) -> dict:
    """Assess availability only; never inspect returns or sealed holdout labels."""
    required = {"ticker", "date", "as_of_time", "quality_finished_at"}
    if not required.issubset(frame.columns) or required_sessions < 1:
        raise ValueError("Point-in-time audit requires Gold lineage and a positive window")
    if frame.empty or set(frame["ticker"]) != set(symbols):
        raise ValueError("Point-in-time audit universe is incomplete")
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate symbol/session in point-in-time audit")
    ordered = frame.sort_values(["ticker", "date"]).copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True)
    ordered["as_of_time"] = pd.to_datetime(ordered["as_of_time"], utc=True)
    ordered["quality_finished_at"] = pd.to_datetime(
        ordered["quality_finished_at"], utc=True,
    )
    sessions, opens = xnys_timeline(ordered["date"])
    ordered["next_open_utc"] = ordered["date"].map(opens)
    ordered["available_at"] = ordered[[
        "as_of_time", "quality_finished_at",
    ]].max(axis=1, skipna=False)
    ordered["eligible"] = ordered["available_at"] < ordered["next_open_utc"]
    per_symbol = {}
    for symbol in symbols:
        group = ordered.loc[ordered["ticker"] == symbol].set_index("date")
        eligible = group["eligible"].reindex(sessions, fill_value=False)
        per_symbol[symbol] = {
            "comparable_sessions": int(len(group)),
            "available_before_next_open": int(sum(eligible)),
            "late_sessions": int(len(group) - sum(eligible)),
            "latest_contiguous_eligible_sessions": contiguous_suffix(eligible.tolist()),
            "eligible_feature_sessions": eligible.index[eligible].strftime("%Y-%m-%d").tolist(),
        }
    return {
        "policy": "eod-quality-approved-before-next-xnys-open-v2",
        "required_contiguous_sessions": required_sessions,
        "point_in_time_window_ready": all(
            item["latest_contiguous_eligible_sessions"] >= required_sessions
            for item in per_symbol.values()
        ),
        "per_symbol": per_symbol,
        "holdout_labels_scored": False,
    }
