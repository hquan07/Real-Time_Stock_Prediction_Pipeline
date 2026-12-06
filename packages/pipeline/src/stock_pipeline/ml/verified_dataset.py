"""Select only fully attested development rows for P3 candidate fitting."""

from __future__ import annotations

import pandas as pd

from stock_pipeline.ml.corporate_actions import load_owner_policy


def development_coverage_ready(evaluation: dict, symbols: list[str], minimum: int) -> bool:
    sessions = evaluation.get("verified_development_sessions_per_symbol", {})
    return set(sessions) == set(symbols) and all(count >= minimum for count in sessions.values())


def filter_verified_development(
    features: pd.DataFrame, *, point_in_time_audit: dict,
    corporate_action_audit: dict, symbols: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Keep each attested symbol row after applying the action exclusion."""
    policy = load_owner_policy()
    if corporate_action_audit.get("decision_id") != policy["decision_id"]:
        raise ValueError("Corporate-action audit is for a different policy")
    if features.empty or set(features["ticker"]) != set(symbols):
        raise ValueError("Development features have an incomplete universe")
    eligible: dict[str, set[str]] = {}
    timely: dict[str, set[str]] = {}
    for symbol in symbols:
        pit = set(point_in_time_audit.get("per_symbol", {}).get(symbol, {}).get(
            "eligible_feature_sessions", []
        ))
        actions = set(corporate_action_audit.get("per_symbol", {}).get(symbol, {}).get(
            "eligible_feature_sessions", []
        ))
        timely[symbol] = pit
        eligible[symbol] = pit & actions
    selected = features.loc[[
        row.date.date().isoformat() in eligible[row.ticker]
        and row.target_session.date().isoformat() in timely[row.ticker]
        for row in features.itertuples()
    ]].copy()
    selected = selected.sort_values(["date", "ticker"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(selected["date"].unique())
    counts = selected.groupby("ticker")["date"].nunique().reindex(symbols, fill_value=0)
    return selected, {
        "action_filter_applied": True,
        "verified_development_sessions": int(len(dates)),
        "verified_development_sessions_per_symbol": counts.to_dict(),
        "excluded_development_rows": int(len(features) - len(selected)),
        "verified_first_feature_session": dates.min().date().isoformat() if len(dates) else None,
        "verified_last_feature_session": dates.max().date().isoformat() if len(dates) else None,
    }


def select_verified_development(features, *, point_in_time_audit, corporate_action_audit, symbols):
    selected, report = filter_verified_development(
        features, point_in_time_audit=point_in_time_audit,
        corporate_action_audit=corporate_action_audit, symbols=symbols,
    )
    minimum = load_owner_policy()["quality"]["minimum_contiguous_point_in_time_sessions"]
    if not development_coverage_ready(report, symbols, minimum):
        counts = report["verified_development_sessions_per_symbol"]
        raise ValueError(f"Verified development sessions by symbol: {counts}; policy requires {minimum} per symbol")
    return selected, report
