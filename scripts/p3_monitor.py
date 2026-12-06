"""Create a read-only P3 feature-health report from two frozen Gold manifests."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from stock_pipeline.ml.corporate_actions import load_owner_policy
from stock_pipeline.ml.research_dataset import load_manifest
from stock_pipeline.ml.research_diagnostics import monitor_new_gold
from stock_pipeline.ml.research_registry import ResearchRegistry

from p3_research_evaluate import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-manifest", required=True, type=Path)
    parser.add_argument("--observed-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    if bool(args.registry) != bool(args.version):
        parser.error("Model age monitoring requires both --registry and --version")

    reference_report, reference = load_manifest(args.reference_manifest)
    observed_report, observed = load_manifest(args.observed_manifest)
    if reference_report["symbols"] != observed_report["symbols"] or (
        datetime.fromisoformat(observed_report["snapshot_at"])
        <= datetime.fromisoformat(reference_report["snapshot_at"])
    ):
        raise ValueError("Observed manifest must be newer and use the same universe")
    result = monitor_new_gold(
        reference, observed,
        reference_cutoff_session=reference_report["cutoff_session"],
        holdout_first_session=reference_report["holdout_first_session"],
    )
    policy = load_owner_policy()
    approved = policy["monitoring_alert_limits_approved"] is True
    alerts = []
    health = result.get("feature_health")
    if args.registry:
        model, _, _ = ResearchRegistry(args.registry).inspect(args.version)
        if model["dataset_fingerprint_sha256"] != reference_report["fingerprint_sha256"]:
            raise ValueError("Monitoring reference differs from the candidate training manifest")
        age = datetime.fromisoformat(observed_report["snapshot_at"]) - datetime.fromisoformat(model["created_at"])
        if age.total_seconds() < 0:
            raise ValueError("Monitoring snapshot predates the candidate")
        result.update(model_version=args.version, model_age_days=age.total_seconds() / 86400)
    if approved:
        limits = policy["monitoring_alert_limits"]
        if health:
            health["thresholds_approved"] = True
            for name, values in health["features"].items():
                if values["missing_fraction"] > limits["max_feature_missing_fraction"]:
                    alerts.append(f"feature_missingness:{name}")
                if values["psi"] is None:
                    alerts.append(f"insufficient_psi_samples:{name}")
                elif values["psi"] > limits["max_feature_psi"]:
                    alerts.append(f"feature_drift:{name}")
        if args.registry and result["model_age_days"] > limits["max_model_age_days"]:
            alerts.append("model_age")
        if not args.registry:
            alerts.append("model_age_unavailable")
        if health:
            result["status"] = "alert" if alerts else "ok"
    result.update({
        "reference_fingerprint_sha256": reference_report["fingerprint_sha256"],
        "observed_fingerprint_sha256": observed_report["fingerprint_sha256"],
        "reference_cutoff_session": reference_report["cutoff_session"],
        "observed_cutoff_session": observed_report["cutoff_session"],
        "reference_snapshot_at": reference_report["snapshot_at"],
        "observed_snapshot_at": observed_report["snapshot_at"],
        "alert_thresholds_approved": approved,
        "thresholds_decision_id": policy.get("thresholds_approval", {}).get("decision_id"),
        "alerts": alerts,
    })
    write_report(args.report, result)
    print(json.dumps({
        "report": str(args.report), "status": result["status"],
        "new_feature_rows": result["new_feature_rows"],
        "holdout_labels_scored": False,
    }, sort_keys=True))
    return 2 if result["status"] == "no_new_sessions" or alerts else 0


if __name__ == "__main__":
    raise SystemExit(main())
