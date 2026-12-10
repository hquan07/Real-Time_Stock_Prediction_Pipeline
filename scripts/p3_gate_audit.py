"""Read-only point-in-time readiness audit for a frozen P3 Gold manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stock_pipeline.ml.corporate_actions import audit_action_snapshots, load_owner_policy
from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.research_dataset import build_research_features, load_manifest
from stock_pipeline.ml.research_evaluation import plan_verified_folds
from stock_pipeline.ml.verified_dataset import development_coverage_ready, filter_verified_development


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path,
                        help="Optional development report for baseline-gate audit")
    parser.add_argument("--actions-dir", type=Path,
                        help="Immutable per-session corporate-action snapshots")
    parser.add_argument("--required-sessions", type=int, default=30)
    args = parser.parse_args()
    policy = load_owner_policy()
    if args.required_sessions < policy["quality"]["minimum_contiguous_point_in_time_sessions"]:
        parser.error("required-sessions cannot weaken the approved owner policy")
    report, frame = load_manifest(args.manifest)
    audit = audit_next_open_availability(
        frame, symbols=report["symbols"],
        required_sessions=args.required_sessions,
    )
    blockers = []
    if not audit["point_in_time_window_ready"]:
        blockers.append("NO_POINT_IN_TIME_WINDOW")
    action_audit = audit_action_snapshots(
        frame, directory=args.actions_dir, symbols=report["symbols"],
        required_sessions=args.required_sessions, snapshot_at=report["snapshot_at"],
    )
    audit["corporate_action_audit"] = action_audit
    if not action_audit["action_window_ready"]:
        blockers.append("NO_VERIFIED_CORPORATE_ACTION_WINDOW")
    features = build_research_features(frame, holdout_first_session=report["holdout_first_session"])
    selected, coverage = filter_verified_development(
        features, point_in_time_audit=audit, corporate_action_audit=action_audit,
        symbols=report["symbols"],
    )
    audit["development_coverage"] = coverage
    audit["planned_verified_folds"] = []
    if development_coverage_ready(coverage, report["symbols"], args.required_sessions):
        try:
            planned = plan_verified_folds(selected, n_splits=policy["development"]["required_purged_folds"])
        except ValueError as error:
            audit["fold_planning_error"] = str(error)
        else:
            audit["planned_verified_folds"] = [[start.date().isoformat(), end.date().isoformat()]
                                              for start, end in planned]
    if not audit["planned_verified_folds"]:
        blockers.append("INSUFFICIENT_VERIFIED_FOLD_DATA")
    if not args.evaluation:
        blockers.append("NO_VERIFIED_DEVELOPMENT_EVALUATION")
    else:
        evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
        if evaluation["dataset_fingerprint_sha256"] != report["fingerprint_sha256"]:
            raise ValueError("Evaluation and Gold manifest fingerprints differ")
        if evaluation["holdout_scored"] is not False:
            raise ValueError("Gate audit refuses an opened holdout")
        baseline = evaluation["development_baseline_gate"]
        audit["development_baseline_gate"] = baseline
        if evaluation.get("evaluation_type") != "verified_point_in_time_development" or (
            evaluation.get("action_filter_applied") is not True
        ) or report.get("verified_development_protocol") != (
            "p3-fixed-verified-development-20261207-v1"
        ) or evaluation.get("verified_development_protocol") != report.get(
            "verified_development_protocol"
        ) or not development_coverage_ready(evaluation, report["symbols"], args.required_sessions):
            blockers.append("NO_VERIFIED_DEVELOPMENT_EVALUATION")
        if len(evaluation.get("folds", [])) != policy["development"]["required_purged_folds"] or not any(
            item["beats_best_baseline_all_folds"] for item in baseline.values()
        ):
            blockers.append("NO_MODEL_BEATS_BASELINE_IN_ALL_FOLDS")
    audit["owner_policy_decision_id"] = policy["decision_id"]
    audit["thresholds_decision_id"] = policy.get("thresholds_approval", {}).get("decision_id")
    audit["owner_decisions_pending"] = [name for name, approved in (
        ("prospective_rmse_limit", policy["prospective"]["numeric_rmse_limit_approved"]),
        ("monitoring_alert_limits", policy["monitoring_alert_limits_approved"]),
        ("holdout_release_and_independent_reviewer", policy["holdout_release_approved"]),
    ) if approved is not True]
    audit["blockers"] = blockers
    print(json.dumps(audit, sort_keys=True, indent=2))
    return 0 if not blockers else 2


if __name__ == "__main__":
    raise SystemExit(main())
