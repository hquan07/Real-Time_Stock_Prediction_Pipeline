"""Try a predeclared Ridge shrinkage grid using nested historical development folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.p3_research_evaluate import write_report
from stock_pipeline.ml.research_dataset import (
    FEATURE_COLUMNS, build_research_features, load_manifest,
)


ALPHAS = (1.0, 10.0, 100.0, 1000.0)
SHRINKAGES = (0.1, 0.25, 0.5, 1.0)
OUTER_FOLDS = 5
INNER_FOLDS = 2


def purged_split(features: pd.DataFrame, start, end) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = features.loc[(features["date"] < start) &
                         (features["target_session"] < start)]
    valid = features.loc[features["date"].between(start, end)]
    if train.empty or valid.empty or train["target_session"].max() >= start:
        raise ValueError("Purged time-series split is invalid")
    return train, valid


def ridge_forecast(train: pd.DataFrame, valid: pd.DataFrame, alpha: float) -> np.ndarray:
    forecast = pd.Series(index=valid.index, dtype=float)
    for symbol in sorted(valid["ticker"].unique()):
        training = train.loc[train["ticker"] == symbol]
        validation = valid.loc[valid["ticker"] == symbol]
        if len(training) < 20 or len(validation) < 2:
            raise ValueError(f"Insufficient nested fold rows for {symbol}")
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(training[list(FEATURE_COLUMNS)], training["target_return"])
        forecast.loc[validation.index] = model.predict(validation[list(FEATURE_COLUMNS)])
    if forecast.isna().any():
        raise ValueError("Nested Ridge forecast is incomplete")
    return forecast.loc[valid.index].to_numpy(dtype=float)


def choose_inner(train: pd.DataFrame) -> tuple[dict | None, dict]:
    dates = pd.DatetimeIndex(train["date"].unique()).sort_values()
    test_size = max(5, (len(dates) - 21) // 3)
    if len(dates) - INNER_FOLDS * test_size < 22:
        raise ValueError("Insufficient outer training history for inner purge")
    splits = []
    for _, test in TimeSeriesSplit(n_splits=INNER_FOLDS, test_size=test_size).split(dates):
        subset = purged_split(train, dates[test[0]], dates[test[-1]])
        splits.append(subset)
    baseline_sse = sum(float(np.square(valid["target_return"].to_numpy(dtype=float)).sum())
                       for _, valid in splits)
    observations = sum(len(valid) for _, valid in splits)
    ranked = []
    for alpha in ALPHAS:
        forecasts = [ridge_forecast(training, valid, alpha)
                     for training, valid in splits]
        for shrinkage in SHRINKAGES:
            sse = sum(float(np.square(
                valid["target_return"].to_numpy(dtype=float) - shrinkage * forecast
            ).sum()) for (_, valid), forecast in zip(splits, forecasts))
            ranked.append((sse, alpha, shrinkage))
    best_sse, alpha, shrinkage = min(ranked)
    selected = ({"alpha": alpha, "shrinkage": shrinkage}
                if best_sse < baseline_sse else None)
    return selected, {
        "baseline_rmse": (baseline_sse / observations) ** 0.5,
        "best_grid_rmse": (best_sse / observations) ** 0.5,
        "selected_model": selected is not None,
        "inner_validation_rows": observations,
    }


def evaluate_probe(features: pd.DataFrame, *, holdout_first_session: str) -> dict:
    dates = pd.DatetimeIndex(features["date"].unique()).sort_values()
    holdout = pd.Timestamp(holdout_first_session, tz="UTC")
    if features.empty or features["target_session"].max() >= holdout:
        raise ValueError("Historical probe touches the sealed holdout")
    if features.groupby("date")["ticker"].nunique().ne(features["ticker"].nunique()).any():
        raise ValueError("Historical development universe is incomplete")
    reports = []
    total_baseline_sse = total_probe_sse = total_rows = 0
    for fold, (_, test) in enumerate(TimeSeriesSplit(n_splits=OUTER_FOLDS).split(dates), 1):
        start, end = dates[test[0]], dates[test[-1]]
        train, valid = purged_split(features, start, end)
        selected, inner = choose_inner(train)
        truth = valid["target_return"].to_numpy(dtype=float)
        prediction = (np.zeros(len(valid)) if selected is None else
                      selected["shrinkage"] * ridge_forecast(train, valid, selected["alpha"]))
        baseline_sse = float(np.square(truth).sum())
        probe_sse = float(np.square(truth - prediction).sum())
        total_baseline_sse += baseline_sse
        total_probe_sse += probe_sse
        total_rows += len(valid)
        reports.append({
            "fold": fold, "train_last_target_session": train["target_session"].max().date().isoformat(),
            "validation_first_session": start.date().isoformat(),
            "validation_last_session": end.date().isoformat(),
            "validation_rows": len(valid), "inner": inner,
            "chosen": selected,
            "baseline_rmse": (baseline_sse / len(valid)) ** 0.5,
            "probe_rmse": (probe_sse / len(valid)) ** 0.5,
            "strictly_below_baseline": probe_sse < baseline_sse,
        })
    return {
        "folds": reports, "folds_strictly_below_baseline": sum(
            fold["strictly_below_baseline"] for fold in reports
        ),
        "overall_baseline_rmse": (total_baseline_sse / total_rows) ** 0.5,
        "overall_probe_rmse": (total_probe_sse / total_rows) ** 0.5,
        "observations": total_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_sha):
        parser.error("code-sha must be a 40-character Git commit SHA")
    source, frame = load_manifest(args.manifest)
    if source.get("research_only") is not True:
        raise ValueError("Nested probe requires a research-only manifest")
    features = build_research_features(
        frame, holdout_first_session=source["holdout_first_session"])
    result = evaluate_probe(features, holdout_first_session=source["holdout_first_session"])
    result.update({
        "evaluation_type": "retrospective_nested_probe_only",
        "dataset_fingerprint_sha256": source["fingerprint_sha256"],
        "code_sha": args.code_sha,
        "feature_rows": len(features),
        "holdout_first_session": source["holdout_first_session"],
        "holdout_scored": False, "promotion_eligible": False,
        "candidate_grid": {"ridge_alpha": ALPHAS, "prediction_shrinkage": SHRINKAGES},
    })
    write_report(args.report, result)
    print(json.dumps({"report": str(args.report),
                      "folds_strictly_below_baseline": result["folds_strictly_below_baseline"],
                      "overall_probe_rmse": result["overall_probe_rmse"],
                      "holdout_scored": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
