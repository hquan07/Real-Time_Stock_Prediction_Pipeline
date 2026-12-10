"""Run a holdout-sealed P3 development evaluation."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import re
import tempfile

import numpy
import pandas
import sklearn

from stock_pipeline.ml.research_dataset import build_research_features, load_manifest
from stock_pipeline.ml.research_evaluation import evaluate_development
from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.corporate_actions import audit_action_snapshots
from stock_pipeline.ml.verified_dataset import select_verified_development


def write_report(path: Path, report: dict) -> None:
    """Publish once; an existing evaluation cannot be overwritten by accident."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False,
        encoding="utf-8",
    ) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--code-sha", required=True,
                        help="Clean checkout commit SHA, verified by the caller")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--actions-dir", type=Path)
    parser.add_argument("--verified-only", action="store_true",
                        help="Fit and score only timely Gold and action-clean development rows")
    args = parser.parse_args()
    if args.splits < 2:
        parser.error("splits must be at least 2")
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_sha):
        parser.error("code-sha must be a 40-character Git commit SHA")
    manifest_report, frame = load_manifest(args.manifest)
    if args.verified_only and manifest_report.get("verified_development_protocol") != (
        "p3-fixed-verified-development-20261207-v1"
    ):
        raise ValueError("Verified evaluation requires the fixed future development cohort")
    features = build_research_features(
        frame, holdout_first_session=manifest_report["holdout_first_session"],
    )
    pit_audit = audit_next_open_availability(
        frame, symbols=manifest_report["symbols"],
    )
    action_audit = audit_action_snapshots(
        frame, directory=args.actions_dir, symbols=manifest_report["symbols"],
        snapshot_at=manifest_report["snapshot_at"],
    )
    filter_report = {"action_filter_applied": False,
                     "verified_development_sessions": 0,
                     "verified_development_sessions_per_symbol": {},
                     "excluded_development_rows": 0}
    if args.verified_only:
        features, filter_report = select_verified_development(
            features, point_in_time_audit=pit_audit,
            corporate_action_audit=action_audit,
            symbols=manifest_report["symbols"],
        )
    report = evaluate_development(
        features,
        dataset_fingerprint=manifest_report["fingerprint_sha256"],
        code_sha=args.code_sha,
        holdout_first_session=manifest_report["holdout_first_session"],
        n_splits=args.splits,
        evaluation_type=("verified_point_in_time_development" if args.verified_only
                         else "retrospective_development_only"),
    )
    report["manifest_snapshot_at"] = manifest_report["snapshot_at"]
    report["manifest_rows"] = manifest_report["rows"]
    report["source"] = manifest_report["source"]
    report["interval"] = manifest_report["interval"]
    report["verified_development_protocol"] = manifest_report.get(
        "verified_development_protocol")
    report["availability_mode"] = (
        "point_in_time" if args.verified_only else manifest_report["availability_mode"]
    )
    report["quality_run_ids"] = sorted(frame["quality_run_id"].unique().tolist())
    report["point_in_time_audit"] = pit_audit
    report["corporate_action_audit"] = action_audit
    report.update(filter_report)
    report["development_feature_rows"] = len(features)
    report["runtime"] = {
        "python": platform.python_version(), "numpy": numpy.__version__,
        "pandas": pandas.__version__, "scikit_learn": sklearn.__version__,
    }
    write_report(args.report, report)
    print(json.dumps({
        "report": str(args.report),
        "dataset_fingerprint_sha256": report["dataset_fingerprint_sha256"],
        "development_feature_rows": report["development_feature_rows"],
        "folds": len(report["folds"]),
        "holdout_scored": report["holdout_scored"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
