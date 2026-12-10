"""Research boundary and fold checks for the first P3 implementation slice."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from stock_pipeline.ml.research_dataset import (
    FEATURE_COLUMNS, build_as_of_features, build_research_features,
    load_feature_contract, load_manifest,
)
from stock_pipeline.ml.research_evaluation import evaluate_development, plan_verified_folds


def test_verified_fold_planner_handles_symbol_specific_exclusions():
    dates = pd.date_range("2026-02-02", periods=37, freq="B", tz="UTC")
    frame = pd.DataFrame([
        {"ticker": symbol, "date": day, "target_session": target}
        for index, (day, target) in enumerate(zip(dates, dates[1:]))
        for symbol in ("AAA", "BBB")
        if symbol == "BBB" or index not in {3, 12, 23}
    ])
    planned = plan_verified_folds(frame, n_splits=5)
    assert len(planned) == 5
    for start, end in planned:
        train = frame.loc[(frame["date"] < start) & (frame["target_session"] < start)]
        valid = frame.loc[frame["date"].between(start, end)]
        assert train.groupby("ticker").size().min() >= 20
        assert valid.groupby("ticker").size().min() >= 2


def _prices() -> pd.DataFrame:
    dates = pd.date_range("2026-01-05", periods=100, freq="B", tz="UTC")
    rows = []
    for symbol, base in (("AAA", 100), ("BBB", 900)):
        for position, day in enumerate(dates):
            close = base * (1.0 + 0.002 * position + 0.01 * np.sin(position / 3))
            rows.append({"ticker": symbol, "date": day, "close": close})
    return pd.DataFrame(rows).sample(frac=1, random_state=9)


def test_holdout_rows_cannot_change_development_features_or_scores():
    prices = _prices()
    holdout = "2026-05-11"
    original = build_research_features(prices, holdout_first_session=holdout)
    changed = prices.copy()
    changed.loc[changed["date"] >= pd.Timestamp(holdout, tz="UTC"), "close"] *= 100
    sealed = build_research_features(changed, holdout_first_session=holdout)
    pd.testing.assert_frame_equal(original, sealed)
    assert original["date"].max() < pd.Timestamp(holdout, tz="UTC")
    assert original["target_session"].max() < pd.Timestamp(holdout, tz="UTC")
    assert original.groupby("ticker")["target_session"].max().eq(
        prices.loc[prices["date"] < pd.Timestamp(holdout, tz="UTC")]
        .groupby("ticker")["date"].max()
    ).all()

    report = evaluate_development(
        original, dataset_fingerprint="fixture", code_sha="fixture",
        holdout_first_session=holdout, n_splits=3,
    )
    assert report == evaluate_development(
        sealed, dataset_fingerprint="fixture", code_sha="fixture",
        holdout_first_session=holdout, n_splits=3,
    )
    assert report["holdout_scored"] is False
    assert report["promotion_eligible"] is False
    assert report["calibration_diagnostic"]["ridge"]["uncertainty_calibrated"] is False
    assert set(report["development_baseline_gate"]) == {"ridge", "random_forest"}
    assert len(report["folds"]) == 3
    for fold in report["folds"]:
        assert fold["train_last_target_session"] < fold["validation_first_session"]
        assert fold["validation_last_session"] < holdout
        assert fold["validation_rows"] == 2 * next(iter(fold["per_symbol"].values()))[
            "validation_rows"
        ]
        assert fold["metrics"]["zero_return"]["direction_accuracy"] is None
        assert fold["metrics"]["zero_return"]["direction_coverage"] == 0
        assert set(fold["metrics"]) == {
            "zero_return", "previous_close", "moving_average_5",
            "ridge", "random_forest",
        }


def test_feature_target_and_lags_stay_within_symbol():
    prices = _prices()
    featured = build_research_features(prices, holdout_first_session="2026-05-11")
    for symbol, group in featured.groupby("ticker"):
        source = prices.loc[prices["ticker"] == symbol].sort_values("date")
        first = group.iloc[0]
        position = source["date"].tolist().index(first["date"])
        assert first["close_lag_10"] == pytest.approx(source.iloc[position - 10]["close"])
        expected = np.log(source.iloc[position + 1]["close"] / first["close"])
        assert first["target_return"] == pytest.approx(expected)


def test_as_of_features_match_offline_and_never_emit_target():
    prices = _prices()
    contract = load_feature_contract()
    assert [entry["name"] for entry in contract["features"]] == list(FEATURE_COLUMNS)
    offline = build_research_features(prices, holdout_first_session="2026-05-11")
    as_of = "2026-03-20"
    online = build_as_of_features(prices, as_of_session=as_of)
    expected = offline.loc[
        offline["date"] == pd.Timestamp(as_of, tz="UTC"),
        ["ticker", "date", *FEATURE_COLUMNS],
    ].sort_values("ticker").reset_index(drop=True)
    pd.testing.assert_frame_equal(online, expected)
    assert "target_return" not in online.columns
    changed = prices.copy()
    changed.loc[changed["date"] > pd.Timestamp(as_of, tz="UTC"), "close"] *= 100
    pd.testing.assert_frame_equal(
        online, build_as_of_features(changed, as_of_session=as_of),
    )


def test_as_of_features_reject_nonfinite_price_return():
    prices = _prices()
    as_of = "2026-03-20"
    prices.loc[prices["date"] == pd.Timestamp(as_of, tz="UTC"), "close"] = 0.0
    with pytest.raises(ValueError, match="Some symbols lack as-of features|Nonfinite as-of feature"):
        build_as_of_features(prices, as_of_session=as_of)


def test_frozen_manifest_fingerprint_rejects_modified_price(tmp_path):
    row = {
        "symbol": "AAA", "session": "2026-01-05", "event_id": "fixture",
        "as_of_time": "2026-01-07T12:00:00+00:00",
        "quality_finished_at": "2026-01-07T11:00:00+00:00",
        "quality_run_id": "quality-fixture", "open": 99.0, "high": 102.0,
        "low": 98.0, "close": 100.0, "volume": 1000,
    }
    canonical = json.dumps([row], sort_keys=True, separators=(",", ":"))
    manifest = {
        "policy": "p3-price-only-retrospective-v1",
        "report": {
            "data_ready": True, "promotion_ready": False,
            "source": "yfinance", "interval": "1d", "rows": 1,
            "symbols": ["AAA"], "snapshot_at": "2026-01-08T00:00:00+00:00",
            "fingerprint_sha256": sha256(canonical.encode()).hexdigest(),
        },
        "rows": [row],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    _, loaded = load_manifest(path)
    assert loaded.iloc[0]["close"] == 100.0
    manifest["rows"][0]["close"] = 101.0
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_manifest(path)
