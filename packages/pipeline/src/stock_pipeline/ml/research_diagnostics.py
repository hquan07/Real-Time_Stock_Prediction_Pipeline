"""Descriptive P3 calibration and monitoring metrics; no unapproved gates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS


def regression_calibration(actual, predicted, *, bins: int = 5) -> dict:
    """Measure binned mean-return bias on out-of-fold predictions only."""
    truth = np.asarray(actual, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if truth.ndim != 1 or truth.shape != forecast.shape or not len(truth) or bins < 2 or (
        not np.isfinite(truth).all() or not np.isfinite(forecast).all()
    ):
        raise ValueError("Calibration requires finite aligned nonempty values")
    edges = np.unique(np.quantile(forecast, np.linspace(0, 1, bins + 1)))
    memberships = np.searchsorted(edges[1:-1], forecast, side="right")
    details = []
    for index in range(len(edges) - 1):
        mask = memberships == index
        if not mask.any():
            continue
        observed = float(truth[mask].mean())
        expected = float(forecast[mask].mean())
        details.append({
            "observations": int(mask.sum()),
            "mean_predicted_return": expected,
            "mean_actual_return": observed,
            "absolute_bias": abs(observed - expected),
        })
    if not details:
        # Constant forecasts have one bin even though all quantile edges match.
        details = [{
            "observations": int(len(truth)),
            "mean_predicted_return": float(forecast.mean()),
            "mean_actual_return": float(truth.mean()),
            "absolute_bias": float(abs(truth.mean() - forecast.mean())),
        }]
    weighted_bias = sum(
        item["observations"] * item["absolute_bias"] for item in details
    ) / len(truth)
    return {
        "method": "out_of_fold_binned_mean_return_bias",
        "weighted_absolute_bias": float(weighted_bias),
        "bins": details,
        "uncertainty_calibrated": False,
    }


def feature_health(reference: pd.DataFrame, observed: pd.DataFrame) -> dict:
    """Report missingness and train-reference PSI without approving thresholds."""
    missing = [column for column in FEATURE_COLUMNS if column not in reference or column not in observed]
    if missing or reference.empty or observed.empty:
        raise ValueError(f"Feature health needs nonempty contract frames: {missing}")
    by_feature = {}
    for column in FEATURE_COLUMNS:
        train = pd.to_numeric(reference[column], errors="coerce").to_numpy(dtype=float)
        live = pd.to_numeric(observed[column], errors="coerce").to_numpy(dtype=float)
        valid_train = train[np.isfinite(train)]
        valid_live = live[np.isfinite(live)]
        missing_fraction = float(1 - len(valid_live) / len(live))
        if len(valid_train) < 20 or len(valid_live) < 5:
            psi = None
        else:
            edges = np.unique(np.quantile(valid_train, np.linspace(0, 1, 11)))
            if len(edges) < 3:
                psi = None
            else:
                interior = edges[1:-1]
                train_bins = np.bincount(
                    np.searchsorted(interior, valid_train, side="right"),
                    minlength=len(edges) - 1,
                ) / len(valid_train)
                live_bins = np.bincount(
                    np.searchsorted(interior, valid_live, side="right"),
                    minlength=len(edges) - 1,
                ) / len(valid_live)
                train_bins = np.maximum(train_bins, 1e-6)
                live_bins = np.maximum(live_bins, 1e-6)
                psi = float(np.sum((live_bins - train_bins) * np.log(live_bins / train_bins)))
        by_feature[column] = {"missing_fraction": missing_fraction, "psi": psi}
    return {
        "observed_rows": len(observed),
        "reference_rows": len(reference),
        "features": by_feature,
        "thresholds_approved": False,
    }


def labeled_performance(predictions: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Score only exact symbol/target-session matches once actual labels exist."""
    required_prediction = {"ticker", "target_session", "predicted_return"}
    required_label = {"ticker", "target_session", "actual_return"}
    if not required_prediction.issubset(predictions) or not required_label.issubset(labels):
        raise ValueError("Missing prediction or label lineage columns")
    if predictions.duplicated(["ticker", "target_session"]).any() or labels.duplicated(
        ["ticker", "target_session"]
    ).any():
        raise ValueError("Duplicate prediction or label key")
    joined = predictions.merge(labels, on=["ticker", "target_session"], how="inner")
    if joined.empty:
        return {"matched": 0, "rmse": None, "mae": None,
                "unmatched_predictions": len(predictions)}
    actual = joined["actual_return"].to_numpy(dtype=float)
    forecast = joined["predicted_return"].to_numpy(dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("Nonfinite realized return")
    return {
        "matched": int(len(joined)),
        "unmatched_predictions": int(len(predictions) - len(joined)),
        "rmse": float(np.sqrt(np.mean((actual - forecast) ** 2))),
        "mae": float(np.mean(np.abs(actual - forecast))),
    }


def monitor_new_gold(
    reference: pd.DataFrame, observed: pd.DataFrame, *,
    reference_cutoff_session: str, holdout_first_session: str,
) -> dict:
    """Describe new feature rows without opening either manifest's labels."""
    from stock_pipeline.ml.feature_engineering.features import (
        add_lag_features, add_return_features, add_rolling_features,
    )

    def feature_rows(frame: pd.DataFrame) -> pd.DataFrame:
        # Keep missing feature values in observed rows: build_features() drops
        # them and would incorrectly make missingness appear to be zero.
        return add_lag_features(add_rolling_features(add_return_features(frame)))

    cutoff = pd.Timestamp(reference_cutoff_session, tz="UTC")
    holdout = pd.Timestamp(holdout_first_session, tz="UTC")
    if holdout > cutoff or reference.empty or observed.empty:
        raise ValueError("Invalid monitoring reference window")
    if set(reference["ticker"]) != set(observed["ticker"]):
        raise ValueError("Monitoring universe differs from reference")
    if reference.duplicated(["ticker", "date"]).any() or observed.duplicated(
        ["ticker", "date"]
    ).any():
        raise ValueError("Duplicate Gold session in monitoring input")
    reference_features = feature_rows(
        reference.loc[reference["date"] < holdout]
    ).dropna(subset=list(FEATURE_COLUMNS))
    observed_features = feature_rows(observed)
    new = observed_features.loc[observed_features["date"] > cutoff]
    if new.empty:
        return {"status": "no_new_sessions", "new_feature_rows": 0,
                "holdout_labels_scored": False}
    if new.groupby("date")["ticker"].nunique().ne(
        len(set(reference["ticker"]))
    ).any():
        raise ValueError("New monitoring sessions are incomplete across symbols")
    health = feature_health(reference_features, new)
    return {
        "status": "descriptive_only",
        "new_feature_rows": int(len(new)),
        "first_new_session": new["date"].min().date().isoformat(),
        "last_new_session": new["date"].max().date().isoformat(),
        "feature_health": health,
        "holdout_labels_scored": False,
    }
