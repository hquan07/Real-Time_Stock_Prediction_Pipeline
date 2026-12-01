"""Select only fully attested development rows for P3 candidate fitting."""

from __future__ import annotations

import pandas as pd

from stock_pipeline.ml.corporate_actions import load_owner_policy


def select_verified_development(
    features: pd.DataFrame, *, point_in_time_audit: dict,
    corporate_action_audit: dict, symbols: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Keep complete dates whose feature and target action windows are verified."""
    policy = load_owner_policy()
    if corporate_action_audit.get("decision_id") != policy["decision_id"]:
        raise ValueError("Corporate-action audit is for a different policy")
    if features.empty or set(features["ticker"]) != set(symbols):
        raise ValueError("Development features have an incomplete universe")
    eligible: dict[str, set[str]] = {}
    for symbol in symbols:
        pit = set(point_in_time_audit.get("per_symbol", {}).get(symbol, {}).get(
            "eligible_feature_sessions", []
        ))
        actions = set(corporate_action_audit.get("per_symbol", {}).get(symbol, {}).get(
            "eligible_feature_sessions", []
        ))
        eligible[symbol] = pit & actions
    selected = features.loc[[
        row.date.date().isoformat() in eligible[row.ticker]
        for row in features.itertuples()
    ]].copy()
    complete = selected.groupby("date")["ticker"].nunique()
    dates = complete.index[complete.eq(len(symbols))]
    selected = selected.loc[selected["date"].isin(dates)].sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)
    minimum = policy["quality"]["minimum_contiguous_point_in_time_sessions"]
    all_complete = features.groupby("date")["ticker"].nunique()
    all_dates = all_complete.index[all_complete.eq(len(symbols))]
    eligible_dates = set(dates)
    longest = current = 0
    for date in all_dates:
        current = current + 1 if date in eligible_dates else 0
        longest = max(longest, current)
    if longest < minimum:
        raise ValueError(
            f"Only {longest} contiguous verified development sessions; "
            f"policy requires {minimum}"
        )
    return selected, {
        "action_filter_applied": True,
        "verified_development_sessions": int(len(dates)),
        "longest_contiguous_verified_development_sessions": longest,
        "excluded_development_rows": int(len(features) - len(selected)),
        "verified_first_feature_session": dates.min().date().isoformat(),
        "verified_last_feature_session": dates.max().date().isoformat(),
    }
