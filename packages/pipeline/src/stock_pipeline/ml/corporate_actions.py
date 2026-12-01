"""Immutable EOD action observations and fail-closed research eligibility."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path

import pandas as pd


POLICY_PATH = Path(__file__).with_name("p3_owner_policy.json")
ACTION_SCHEMA = "p3-yfinance-actions-v1"


def load_owner_policy() -> dict:
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if policy["version"] != "p3-eod-research-policy-v1" or (
        policy["corporate_actions"]["exclude_action_and_following_feature_sessions"] != 10
    ):
        raise ValueError("Unsupported P3 owner policy")
    return policy


def audit_action_snapshots(
    frame: pd.DataFrame, *, directory: Path | None, symbols: list[str],
    required_sessions: int = 30, snapshot_at: str | None = None,
) -> dict:
    """Require timely matched action attestations around each forecast row."""
    required = {
        "ticker", "date", "event_id", "quality_run_id",
        "as_of_time", "quality_finished_at",
    }
    if not required.issubset(frame) or required_sessions < 1:
        raise ValueError("Action audit requires Gold lineage and a positive window")
    if frame.empty or set(frame["ticker"]) != set(symbols) or frame.duplicated(
        ["ticker", "date"]
    ).any():
        raise ValueError("Action audit Gold universe is incomplete or duplicated")
    policy = load_owner_policy()
    ordered = frame.sort_values(["ticker", "date"]).copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True)
    dates = sorted(ordered["date"].unique())
    observations: dict[tuple[str, pd.Timestamp], tuple[bool, datetime]] = {}
    for date in dates:
        session = pd.Timestamp(date).date().isoformat()
        path = directory / f"{session}.json" if directory else None
        if path is None or not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != ACTION_SCHEMA or payload.get("session") != session or (
            payload.get("policy_version") != policy["version"]
        ) or payload.get("source") != "yfinance" or not payload.get(
            "source_library_version"
        ):
            raise ValueError(f"Action snapshot contract mismatch for {session}")
        rows = payload.get("rows", [])
        if len(rows) != len(symbols) or {row.get("symbol") for row in rows} != set(symbols):
            raise ValueError(f"Action snapshot universe mismatch for {session}")
        stamp = datetime.fromisoformat(payload["observed_at"])
        if stamp.tzinfo is None:
            raise ValueError("Action observation must have timezone")
        if snapshot_at is not None and stamp > datetime.fromisoformat(snapshot_at):
            raise ValueError("Action observation is newer than frozen Gold snapshot")
        gold = ordered.loc[ordered["date"] == date].set_index("ticker")
        if set(gold.index) != set(symbols):
            raise ValueError("Gold action session has incomplete universe")
        for row in rows:
            symbol = row["symbol"]
            if str(gold.loc[symbol, "event_id"]).strip() != row.get("event_id") or (
                gold.loc[symbol, "quality_run_id"] != row.get("quality_run_id")
            ) or row.get("bar_match_verified") is not True:
                raise ValueError("Action snapshot does not match Gold lineage")
            available_at = max(
                pd.Timestamp(gold.loc[symbol, "as_of_time"]),
                pd.Timestamp(gold.loc[symbol, "quality_finished_at"]),
            )
            if stamp < available_at.to_pydatetime():
                raise ValueError("Action observation predates quality-approved Gold")
            dividend = float(row["dividend"])
            split = float(row["split_ratio"])
            if not isfinite(dividend) or not isfinite(split) or dividend < 0 or split < 0:
                raise ValueError("Invalid corporate action value")
            observations[(symbol, pd.Timestamp(date))] = (
                dividend > 0 or split > 0, stamp.astimezone(timezone.utc),
            )
    per_symbol = {}
    for symbol in symbols:
        group = ordered.loc[ordered["ticker"] == symbol].reset_index(drop=True)
        flags = []
        # Two following observed sessions are needed: one for the target label
        # and one to verify the action observation for that target session.
        for index in range(max(0, len(group) - 2)):
            if index < 10:
                flags.append(False)
                continue
            window = []
            for prior in range(index - 10, index + 2):
                date = group.loc[prior, "date"]
                observed = observations.get((symbol, date))
                next_session = group.loc[prior + 1, "date"]
                next_open = pd.Timestamp(
                    next_session.date().isoformat() + " 09:30",
                    tz="America/New_York",
                ).tz_convert("UTC")
                if observed is None or pd.Timestamp(observed[1]) > next_open:
                    window.append(None)
                else:
                    window.append(observed[0])
            flags.append(all(value is False for value in window))
        suffix = 0
        for eligible in reversed(flags):
            if not eligible:
                break
            suffix += 1
        per_symbol[symbol] = {
            "comparable_sessions": len(flags),
            "action_clean_sessions": sum(flags),
            "latest_contiguous_action_clean_sessions": suffix,
            "eligible_feature_sessions": [
                group.loc[index, "date"].date().isoformat()
                for index, eligible in enumerate(flags) if eligible
            ],
        }
    return {
        "policy_version": policy["version"],
        "decision_id": policy["decision_id"],
        "required_contiguous_sessions": required_sessions,
        "action_window_ready": all(
            item["latest_contiguous_action_clean_sessions"] >= required_sessions
            for item in per_symbol.values()
        ),
        "per_symbol": per_symbol,
        "holdout_labels_scored": False,
    }
