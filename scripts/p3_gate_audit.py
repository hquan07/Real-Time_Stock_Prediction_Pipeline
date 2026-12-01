"""Read-only point-in-time readiness audit for a frozen P3 Gold manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.research_dataset import load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path,
                        help="Optional development report for baseline-gate audit")
    parser.add_argument("--required-sessions", type=int, default=30)
    args = parser.parse_args()
    report, frame = load_manifest(args.manifest)
    audit = audit_next_open_availability(
        frame, symbols=report["symbols"],
        required_sessions=args.required_sessions,
    )
    blockers = []
    if not audit["point_in_time_window_ready"]:
        blockers.append("NO_POINT_IN_TIME_WINDOW")
    if args.evaluation:
        evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
        if evaluation["dataset_fingerprint_sha256"] != report["fingerprint_sha256"]:
            raise ValueError("Evaluation and Gold manifest fingerprints differ")
        if evaluation["holdout_scored"] is not False:
            raise ValueError("Gate audit refuses an opened holdout")
        baseline = evaluation["development_baseline_gate"]
        audit["development_baseline_gate"] = baseline
        if not any(item["beats_best_baseline_all_folds"] for item in baseline.values()):
            blockers.append("NO_MODEL_BEATS_BASELINE_IN_ALL_FOLDS")
    audit["blockers"] = blockers
    print(json.dumps(audit, sort_keys=True, indent=2))
    return 0 if not blockers else 2


if __name__ == "__main__":
    raise SystemExit(main())
