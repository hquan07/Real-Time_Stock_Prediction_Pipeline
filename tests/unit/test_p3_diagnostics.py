"""P3 diagnostics report data quality without inventing approved limits."""

import numpy as np
import pandas as pd
import pytest

from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS
from stock_pipeline.ml.research_diagnostics import (
    feature_health, labeled_performance, monitor_new_gold, regression_calibration,
)


def test_calibration_is_descriptive_and_constant_baseline_is_defined():
    perfect = regression_calibration([0.01, -0.01, 0.02, -0.02],
                                     [0.01, -0.01, 0.02, -0.02])
    assert perfect["weighted_absolute_bias"] == pytest.approx(0)
    assert perfect["uncertainty_calibrated"] is False
    flat = regression_calibration([0.01, 0.03], [0.0, 0.0])
    assert flat["weighted_absolute_bias"] == pytest.approx(0.02)
    assert len(flat["bins"]) == 1


def test_feature_health_reports_missingness_and_shift_without_approval():
    reference = pd.DataFrame({
        column: np.arange(100, dtype=float) for column in FEATURE_COLUMNS
    })
    observed = reference.iloc[:20].copy() + 100
    observed.loc[observed.index[:4], "ma_5"] = np.nan
    report = feature_health(reference, observed)
    assert report["features"]["ma_5"]["missing_fraction"] == pytest.approx(0.2)
    assert report["features"]["log_return"]["psi"] > 0
    assert report["thresholds_approved"] is False


def test_labeled_performance_only_scores_matching_target_sessions():
    predictions = pd.DataFrame([
        {"ticker": "AAA", "target_session": "2026-12-01", "predicted_return": 0.01},
        {"ticker": "AAA", "target_session": "2026-12-02", "predicted_return": 0.02},
    ])
    labels = pd.DataFrame([
        {"ticker": "AAA", "target_session": "2026-12-01", "actual_return": 0.03},
    ])
    report = labeled_performance(predictions, labels)
    assert report["matched"] == 1
    assert report["unmatched_predictions"] == 1
    assert report["rmse"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="Duplicate"):
        labeled_performance(predictions, pd.concat([labels, labels]))


def test_new_gold_monitoring_does_not_open_holdout_labels():
    dates = pd.date_range("2026-01-02", periods=60, freq="B", tz="UTC")
    observed = pd.DataFrame([
        {"ticker": symbol, "date": date,
         "close": 100 + index + (index % 3) / 10}
        for symbol in ("AAA", "BBB")
        for index, date in enumerate(dates)
    ])
    reference = observed.loc[observed["date"] <= dates[49]].copy()
    kwargs = {
        "reference_cutoff_session": dates[49].date().isoformat(),
        "holdout_first_session": dates[44].date().isoformat(),
    }
    report = monitor_new_gold(reference, observed, **kwargs)
    assert report["status"] == "descriptive_only"
    assert report["new_feature_rows"] == 20
    assert report["holdout_labels_scored"] is False
    assert report["feature_health"]["thresholds_approved"] is False
    assert monitor_new_gold(reference, reference, **kwargs)["status"] == "no_new_sessions"

    missing_value = observed.copy()
    missing_value.loc[
        (missing_value["ticker"] == "AAA") & (missing_value["date"] == dates[-1]),
        "close",
    ] = np.nan
    missing_report = monitor_new_gold(reference, missing_value, **kwargs)
    assert missing_report["feature_health"]["features"]["log_return"][
        "missing_fraction"
    ] > 0

    incomplete = observed.loc[~((observed["ticker"] == "BBB") & (
        observed["date"] == dates[-1]
    ))]
    with pytest.raises(ValueError, match="incomplete"):
        monitor_new_gold(reference, incomplete, **kwargs)
