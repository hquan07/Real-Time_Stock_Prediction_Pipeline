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
from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.corporate_actions import audit_action_snapshots
from stock_pipeline.ml.verified_dataset import select_verified_development
from stock_pipeline.ml.mlflow_tracking import MlflowTracker
from stock_pipeline.ml.research_registry import ResearchRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--model", choices=("ridge", "random_forest"), required=True)
    parser.add_argument("--code-sha", required=True)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--mlflow-uri",
                        help="Explicit MLflow tracking URI; omitted means local-only candidate")
    parser.add_argument("--actions-dir", type=Path)
    parser.add_argument("--verified-only", action="store_true",
                        help="Fit and score only timely Gold and action-clean development rows")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_sha):
        parser.error("code-sha must be a 40-character commit SHA")
    report, rows = load_manifest(args.manifest)
    if args.verified_only and report.get("verified_development_protocol") != (
        "p3-fixed-verified-development-20261207-v1"
    ):
        raise ValueError("Verified candidate requires the fixed future development cohort")
    features = build_research_features(
        rows, holdout_first_session=report["holdout_first_session"],
    )
    pit_audit = audit_next_open_availability(rows, symbols=report["symbols"])
    action_audit = audit_action_snapshots(
        rows, directory=args.actions_dir, symbols=report["symbols"],
        snapshot_at=report["snapshot_at"],
    )
    filter_report = {"action_filter_applied": False,
                     "verified_development_sessions": 0,
                     "verified_development_sessions_per_symbol": {},
                     "excluded_development_rows": 0}
    if args.verified_only:
        features, filter_report = select_verified_development(
            features, point_in_time_audit=pit_audit,
            corporate_action_audit=action_audit, symbols=report["symbols"],
        )
    evaluation = evaluate_development(
        features, dataset_fingerprint=report["fingerprint_sha256"],
        code_sha=args.code_sha,
        holdout_first_session=report["holdout_first_session"],
        n_splits=args.splits,
        evaluation_type=("verified_point_in_time_development" if args.verified_only
                         else "retrospective_development_only"),
    )
    evaluation.update({
        "source": report["source"], "interval": report["interval"],
        "verified_development_protocol": report.get("verified_development_protocol"),
        "availability_mode": (
            "point_in_time" if args.verified_only else report["availability_mode"]
        ),
        "manifest_snapshot_at": report["snapshot_at"],
        "manifest_rows": report["rows"],
        "quality_run_ids": sorted(rows["quality_run_id"].unique().tolist()),
        "point_in_time_audit": pit_audit,
        "corporate_action_audit": action_audit,
        **filter_report,
    })
    models = {}
    for symbol, group in features.groupby("ticker"):
        model = _model(args.model)
        model.fit(group[list(FEATURE_COLUMNS)], group["target_return"])
        models[symbol] = model
    lock = (Path(__file__).resolve().parents[1] / "requirements-ml-p3.lock").read_text()
    registry = ResearchRegistry(args.registry)
    version = registry.create_candidate(
        model_type=args.model, models=models, evaluation=evaluation,
        feature_contract=load_feature_contract(), runtime_lock=lock,
    )
    tracking_run_id = None
    if args.mlflow_uri:
        tracking_run_id = MlflowTracker(args.mlflow_uri).log_candidate(
            version=version, model_type=args.model, evaluation=evaluation,
        )
        registry.attach_tracking(version, tracking_run_id)
    print(json.dumps({
        "version": version, "state": "candidate", "models": len(models),
        "tracking_run_id": tracking_run_id,
        "holdout_scored": False, "promotion_eligible": False,
        "beats_best_baseline_all_folds": evaluation["development_baseline_gate"]
        [args.model]["beats_best_baseline_all_folds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
