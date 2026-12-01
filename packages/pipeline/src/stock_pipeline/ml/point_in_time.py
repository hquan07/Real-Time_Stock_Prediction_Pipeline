"""Audit whether EOD Gold bars were usable before the next XNYS open."""

from __future__ import annotations

import pandas as pd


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
    ordered["next_session"] = ordered.groupby("ticker")["date"].shift(-1)
    comparable = ordered.loc[ordered["next_session"].notna()].copy()
    if comparable.empty:
        raise ValueError("No next-session boundary exists for the audit")
    # 09:30 local NY is a conservative latest cutoff for an EOD-to-next-open
    # forecast. This is a readiness diagnostic, not an approved live SLA.
    comparable["next_open_utc"] = pd.to_datetime(
        comparable["next_session"].dt.strftime("%Y-%m-%d 09:30")
    ).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    comparable["available_at"] = comparable[[
        "as_of_time", "quality_finished_at",
    ]].max(axis=1)
    comparable["eligible"] = comparable["available_at"] <= comparable["next_open_utc"]
    per_symbol = {}
    for symbol in symbols:
        group = comparable.loc[comparable["ticker"] == symbol]
        eligible = group["eligible"].tolist()
        suffix = 0
        for value in reversed(eligible):
            if not value:
                break
            suffix += 1
        per_symbol[symbol] = {
            "comparable_sessions": int(len(group)),
            "available_before_next_open": int(sum(eligible)),
            "late_sessions": int(len(group) - sum(eligible)),
            "latest_contiguous_eligible_sessions": suffix,
            "eligible_feature_sessions": group.loc[group["eligible"], "date"].dt.strftime(
                "%Y-%m-%d"
            ).tolist(),
        }
    return {
        "policy": "eod-quality-approved-before-next-xnys-open-v1",
        "required_contiguous_sessions": required_sessions,
        "point_in_time_window_ready": all(
            item["latest_contiguous_eligible_sessions"] >= required_sessions
            for item in per_symbol.values()
        ),
        "per_symbol": per_symbol,
        "holdout_labels_scored": False,
    }
