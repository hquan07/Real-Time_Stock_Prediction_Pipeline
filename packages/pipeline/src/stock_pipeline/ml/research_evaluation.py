"""Date-aligned, holdout-sealed walk-forward evaluation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION
from stock_pipeline.ml.research_diagnostics import regression_calibration


MODEL_NAMES = ("ridge", "random_forest")
BASELINE_NAMES = ("zero_return", "previous_close", "moving_average_5")


def _metrics(actual: list[float], predicted: list[float]) -> dict:
    truth = np.asarray(actual, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if not len(truth) or truth.shape != forecast.shape:
        raise ValueError("Metrics require nonempty aligned arrays")
    directional = np.sign(forecast) != 0
    return {
        "rmse": float(np.sqrt(np.mean((truth - forecast) ** 2))),
        "mae": float(np.mean(np.abs(truth - forecast))),
        "direction_accuracy": (
            float(np.mean(np.sign(truth[directional]) == np.sign(forecast[directional])))
            if directional.any() else None
        ),
        "direction_coverage": float(np.mean(directional)),
        "observations": int(len(truth)),
    }


def _model(name: str):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_leaf=3,
            random_state=42, n_jobs=1,
        )
    raise ValueError(f"Unknown model: {name}")


def _purged_fold(features: pd.DataFrame, start, end) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        features.loc[(features["date"] < start) & (features["target_session"] < start)],
        features.loc[features["date"].between(start, end)],
    )


def plan_verified_folds(features: pd.DataFrame, *, n_splits: int) -> list[tuple]:
    """Choose shared date boundaries using eligible row counts only."""
    dates = pd.DatetimeIndex(features["date"].unique()).sort_values()
    symbols = sorted(features["ticker"].unique())
    for test_size in range((len(dates) - 20) // n_splits, 1, -1):
        boundaries = [(dates[test[0]], dates[test[-1]]) for _, test in
                      TimeSeriesSplit(n_splits=n_splits, test_size=test_size).split(dates)]
        for start, end in boundaries:
            train, validation = _purged_fold(features, start, end)
            train_counts = train.groupby("ticker").size().reindex(symbols, fill_value=0)
            valid_counts = validation.groupby("ticker").size().reindex(symbols, fill_value=0)
            if train_counts.min() < 20 or valid_counts.min() < 2:
                break
        else:
            return boundaries
    raise ValueError(f"Insufficient samples for {n_splits} purged folds with 20 train and 2 validation rows per symbol")


def evaluate_development(
    features: pd.DataFrame, *, dataset_fingerprint: str, code_sha: str,
    holdout_first_session: str, n_splits: int = 5,
    evaluation_type: str = "retrospective_development_only",
) -> dict:
    """Fit within each symbol/fold; never select or score holdout rows."""
    if evaluation_type not in {
        "retrospective_development_only", "verified_point_in_time_development",
    }:
        raise ValueError("Unknown development evaluation type")
    holdout = pd.Timestamp(holdout_first_session, tz="UTC")
    if features.empty or (features["date"] >= holdout).any() or (
        features["target_session"] >= holdout
    ).any():
        raise ValueError("Development features touch the sealed holdout")
    if features.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date in research features")
    if n_splits < 2:
        raise ValueError("At least two walk-forward splits are required")
    dates = pd.DatetimeIndex(features["date"].unique()).sort_values()
    symbols = sorted(features["ticker"].unique())
    if len(dates) <= n_splits + 20:
        raise ValueError("Insufficient development sessions for walk-forward")
    if evaluation_type == "verified_point_in_time_development":
        boundaries = plan_verified_folds(features, n_splits=n_splits)
    else:
        if features.groupby("date")["ticker"].nunique().ne(len(symbols)).any():
            raise ValueError("Development dates are not complete across symbols")
        boundaries = [(dates[test[0]], dates[test[-1]]) for _, test in
                      TimeSeriesSplit(n_splits=n_splits).split(dates)]
    predictions: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    actuals: dict[str, list[float]] = defaultdict(list)
    regimes: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    fold_reports = []
    for fold_number, (validation_start, validation_end) in enumerate(boundaries, start=1):
        # A row whose next-session label reaches validation is purged from train.
        train, validation = _purged_fold(features, validation_start, validation_end)
        if train.empty or validation.empty or train["target_session"].max() >= validation_start:
            raise ValueError("Walk-forward label embargo failed")
        fold_report = {
            "fold": fold_number,
            "train_last_feature_session": train["date"].max().date().isoformat(),
            "train_last_target_session": train["target_session"].max().date().isoformat(),
            "validation_first_session": validation_start.date().isoformat(),
            "validation_last_session": validation_end.date().isoformat(),
            "train_rows": int(len(train)), "validation_rows": int(len(validation)),
            "per_symbol": {},
        }
        fold_actual = []
        fold_predictions = {name: [] for name in (*BASELINE_NAMES, *MODEL_NAMES)}
        for symbol in symbols:
            train_symbol = train.loc[train["ticker"] == symbol]
            valid_symbol = validation.loc[validation["ticker"] == symbol]
            if len(train_symbol) < 20 or len(valid_symbol) < 2:
                raise ValueError(f"Insufficient fold samples for {symbol}")
            X_train = train_symbol[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
            y_train = train_symbol["target_return"].to_numpy(dtype=float)
            X_valid = valid_symbol[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
            y_valid = valid_symbol["target_return"].to_numpy(dtype=float)
            actuals[symbol].extend(y_valid.tolist())
            regimes[symbol]["high_threshold"].extend(
                [float(train_symbol["volatility_10"].median())] * len(valid_symbol)
            )
            regimes[symbol]["observed_volatility"].extend(
                valid_symbol["volatility_10"].to_numpy(dtype=float).tolist()
            )
            baselines = {
                "zero_return": np.zeros_like(y_valid),
                # A previous-close price forecast equals zero log return.
                "previous_close": np.zeros_like(y_valid),
                "moving_average_5": np.log(
                    valid_symbol["ma_5"].to_numpy(dtype=float)
                    / valid_symbol["close"].to_numpy(dtype=float)
                ),
            }
            for name, prediction in baselines.items():
                predictions[symbol][name].extend(prediction.tolist())
                fold_predictions[name].extend(prediction.tolist())
            for name in MODEL_NAMES:
                model = _model(name)
                model.fit(X_train, y_train)
                forecast = model.predict(X_valid).tolist()
                predictions[symbol][name].extend(forecast)
                fold_predictions[name].extend(forecast)
            fold_actual.extend(y_valid.tolist())
            fold_report["per_symbol"][symbol] = {
                "train_rows": int(len(train_symbol)),
                "validation_rows": int(len(valid_symbol)),
                "metrics": {
                    name: _metrics(y_valid.tolist(), predictions[symbol][name][-len(y_valid):])
                    for name in (*BASELINE_NAMES, *MODEL_NAMES)
                },
            }
        fold_report["metrics"] = {
            name: _metrics(fold_actual, fold_predictions[name])
            for name in (*BASELINE_NAMES, *MODEL_NAMES)
        }
        fold_reports.append(fold_report)

    by_symbol = {
        symbol: {
            name: _metrics(actuals[symbol], predictions[symbol][name])
            for name in (*BASELINE_NAMES, *MODEL_NAMES)
        }
        for symbol in symbols
    }
    overall = {
        name: _metrics(
            [value for symbol in symbols for value in actuals[symbol]],
            [value for symbol in symbols for value in predictions[symbol][name]],
        )
        for name in (*BASELINE_NAMES, *MODEL_NAMES)
    }
    by_regime = {}
    for regime in ("low_volatility", "high_volatility"):
        selected_actual = []
        selected_predictions = {name: [] for name in (*BASELINE_NAMES, *MODEL_NAMES)}
        for symbol in symbols:
            high = np.asarray(regimes[symbol]["observed_volatility"]) >= np.asarray(
                regimes[symbol]["high_threshold"]
            )
            mask = high if regime == "high_volatility" else ~high
            selected_actual.extend(np.asarray(actuals[symbol])[mask].tolist())
            for name in selected_predictions:
                selected_predictions[name].extend(
                    np.asarray(predictions[symbol][name])[mask].tolist()
                )
        by_regime[regime] = {
            name: _metrics(selected_actual, values)
            for name, values in selected_predictions.items()
        } if selected_actual else {}

    baseline_gate = {
        name: {
            "beats_best_baseline_all_folds": all(
                fold["metrics"][name]["rmse"] < min(
                    fold["metrics"][baseline]["rmse"] for baseline in BASELINE_NAMES
                )
                for fold in fold_reports
            ),
            "folds_beating_best_baseline": sum(
                fold["metrics"][name]["rmse"] < min(
                    fold["metrics"][baseline]["rmse"] for baseline in BASELINE_NAMES
                )
                for fold in fold_reports
            ),
        }
        for name in MODEL_NAMES
    }
    calibration = {
        name: regression_calibration(
            [value for symbol in symbols for value in actuals[symbol]],
            [value for symbol in symbols for value in predictions[symbol][name]],
        )
        for name in (*BASELINE_NAMES, *MODEL_NAMES)
    }

    return {
        "evaluation_type": evaluation_type,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "code_sha": code_sha,
        "holdout_first_session": holdout_first_session,
        "holdout_scored": False,
        "promotion_eligible": False,
        "symbols": symbols,
        "folds": fold_reports,
        "development_baseline_gate": baseline_gate,
        "calibration_diagnostic": calibration,
        "metrics": {"overall": overall, "by_symbol": by_symbol,
                    "by_regime": by_regime},
    }
