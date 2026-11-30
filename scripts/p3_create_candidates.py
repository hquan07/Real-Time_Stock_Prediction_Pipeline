"""Fit P3 research candidates from a frozen Gold snapshot without activation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from stock_pipeline.ml.research_dataset import (
    FEATURE_COLUMNS, build_research_features, load_feature_contract,
    load_manifest,
)
from stock_pipeline.ml.research_evaluation import _model, evaluate_development
from stock_pipeline.ml.research_registry import ResearchRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--model", choices=("ridge", "random_forest"), required=True)
    parser.add_argument("--code-sha", required=True)
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_sha):
        parser.error("code-sha must be a 40-character commit SHA")
    report, rows = load_manifest(args.manifest)
    features = build_research_features(
        rows, holdout_first_session=report["holdout_first_session"],
    )
    evaluation = evaluate_development(
        features, dataset_fingerprint=report["fingerprint_sha256"],
        code_sha=args.code_sha,
        holdout_first_session=report["holdout_first_session"],
        n_splits=args.splits,
    )
    evaluation.update({
        "source": report["source"], "interval": report["interval"],
        "availability_mode": report["availability_mode"],
        "manifest_snapshot_at": report["snapshot_at"],
        "manifest_rows": report["rows"],
        "quality_run_ids": sorted(rows["quality_run_id"].unique().tolist()),
    })
    models = {}
    for symbol, group in features.groupby("ticker"):
        model = _model(args.model)
        model.fit(group[list(FEATURE_COLUMNS)], group["target_return"])
        models[symbol] = model
    lock = (Path(__file__).resolve().parents[1] / "requirements-ml-p3.lock").read_text()
    version = ResearchRegistry(args.registry).create_candidate(
        model_type=args.model, models=models, evaluation=evaluation,
        feature_contract=load_feature_contract(), runtime_lock=lock,
    )
    print(json.dumps({
        "version": version, "state": "candidate", "models": len(models),
        "holdout_scored": False, "promotion_eligible": False,
        "beats_best_baseline_all_folds": evaluation["development_baseline_gate"]
        [args.model]["beats_best_baseline_all_folds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
