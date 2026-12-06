"""Verified development keeps only attested, complete symbol sessions."""

import pandas as pd
import pytest

from stock_pipeline.ml.verified_dataset import select_verified_development


def test_verification_excludes_unattested_or_action_affected_rows():
    dates = pd.date_range("2026-01-05", periods=46, freq="B", tz="UTC")
    features = pd.DataFrame([
        {"ticker": symbol, "date": day, "target_session": target}
        for day, target in zip(dates, dates[1:]) for symbol in ("AAA", "BBB")
    ])
    all_dates = [date.date().isoformat() for date in dates]
    pit = {"per_symbol": {
        symbol: {"eligible_feature_sessions": all_dates}
        for symbol in ("AAA", "BBB")
    }}
    action = {"decision_id": "P3-OWNER-2026-12-02-01", "per_symbol": {
        "AAA": {"eligible_feature_sessions": all_dates[:5] + all_dates[16:]},
        "BBB": {"eligible_feature_sessions": all_dates},
    }}
    selected, report = select_verified_development(
        features, point_in_time_audit=pit, corporate_action_audit=action,
        symbols=["AAA", "BBB"],
    )
    assert report["verified_development_sessions_per_symbol"] == {"AAA": 34, "BBB": 45}
    assert report["excluded_development_rows"] == 11
    observed = selected.assign(session=selected["date"].dt.date.astype(str))
    assert set(observed.loc[observed["ticker"] == "AAA", "session"]).isdisjoint(all_dates[5:16])
    assert set(all_dates[5:16]).issubset(observed.loc[observed["ticker"] == "BBB", "session"])

    action["per_symbol"]["AAA"]["eligible_feature_sessions"] = all_dates[17:]
    with pytest.raises(ValueError, match="policy requires 30"):
        select_verified_development(
            features, point_in_time_audit=pit, corporate_action_audit=action,
            symbols=["AAA", "BBB"],
        )
