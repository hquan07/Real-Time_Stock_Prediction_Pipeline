"""Create a read-only P3 feature-health report from two frozen Gold manifests."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from stock_pipeline.ml.research_dataset import load_manifest
from stock_pipeline.ml.research_diagnostics import monitor_new_gold

from p3_research_evaluate import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-manifest", required=True, type=Path)
    parser.add_argument("--observed-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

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
    result.update({
        "reference_fingerprint_sha256": reference_report["fingerprint_sha256"],
        "observed_fingerprint_sha256": observed_report["fingerprint_sha256"],
        "reference_cutoff_session": reference_report["cutoff_session"],
        "observed_cutoff_session": observed_report["cutoff_session"],
        "reference_snapshot_at": reference_report["snapshot_at"],
        "observed_snapshot_at": observed_report["snapshot_at"],
        "alert_thresholds_approved": False,
    })
    write_report(args.report, result)
    print(json.dumps({
        "report": str(args.report), "status": result["status"],
        "new_feature_rows": result["new_feature_rows"],
        "holdout_labels_scored": False,
    }, sort_keys=True))
    return 2 if result["status"] == "no_new_sessions" else 0


if __name__ == "__main__":
    raise SystemExit(main())
