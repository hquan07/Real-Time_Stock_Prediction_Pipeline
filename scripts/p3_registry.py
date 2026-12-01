"""Inspect or manually transition a P3 candidate using an approval JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stock_pipeline.ml.research_registry import ResearchRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--version")
    parser.add_argument("--to", choices=("validated", "paper", "champion", "archived"))
    parser.add_argument("--approval-file", type=Path)
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    registry = ResearchRegistry(args.registry)
    if args.rollback:
        if args.version or args.to or not args.approval_file:
            parser.error("rollback needs only an approval file")
        version = registry.rollback_champion(json.loads(args.approval_file.read_text()))
        print(json.dumps({"champion_version": version, "action": "rollback"}))
        return 0
    if not args.version:
        parser.error("version is required for inspect or transition")
    if args.to:
        if not args.approval_file:
            parser.error("transition requires an approval file")
        registry.transition(args.version, args.to, json.loads(args.approval_file.read_text()))
    elif args.approval_file:
        parser.error("approval file requires a transition or rollback")
    metadata, status, evaluation = registry.inspect(args.version)
    print(json.dumps({
        "version": args.version, "state": status["state"],
        "model_type": metadata["model_type"],
        "holdout_scored": evaluation["holdout_scored"],
        "development_baseline_gate": evaluation["development_baseline_gate"]
        [metadata["model_type"]],
        "approval_events": len(status["history"]),
        "tracking_run_id": status.get("tracking_run_id"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
