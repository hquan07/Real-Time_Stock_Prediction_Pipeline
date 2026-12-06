"""Exercise the P3 research path on frozen historical Gold without opening gates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

from p3_research_evaluate import write_report
from stock_pipeline.ml.research_dataset import load_manifest


SCRIPT_DIR = Path(__file__).resolve().parent


def run_rehearsal(manifest: Path, output_root: Path, code_sha: str,
                  actions_dir: Path | None = None) -> dict:
    """Evaluate historical data and preserve an explicit, research-only result."""
    if not re.fullmatch(r"[0-9a-f]{40}", code_sha):
        raise ValueError("code-sha must be a 40-character Git commit SHA")
    source, _ = load_manifest(manifest)
    if source.get("research_only") is not True or source.get("promotion_ready") is not False:
        raise ValueError("Historical rehearsal requires a research-only manifest")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = output_root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    evaluation_path = directory / "evaluation.json"
    evaluation_command = [
        sys.executable, str(SCRIPT_DIR / "p3_research_evaluate.py"),
        "--manifest", str(manifest), "--report", str(evaluation_path),
        "--code-sha", code_sha,
    ]
    # The default evaluator is deliberately retrospective; never pass --verified-only.
    if actions_dir is not None:
        evaluation_command += ["--actions-dir", str(actions_dir)]
    subprocess.run(evaluation_command, check=True)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if (evaluation["evaluation_type"] != "retrospective_development_only"
            or evaluation["holdout_scored"] is not False
            or evaluation["promotion_eligible"] is not False):
        raise ValueError("Historical evaluation crossed the research boundary")

    audit_command = [
        sys.executable, str(SCRIPT_DIR / "p3_gate_audit.py"),
        "--manifest", str(manifest),
        "--evaluation", str(evaluation_path),
    ]
    if actions_dir is not None:
        audit_command += ["--actions-dir", str(actions_dir)]
    audit_process = subprocess.run(audit_command, capture_output=True, text=True,
                                   check=False)
    if audit_process.returncode != 2:
        raise RuntimeError(
            "Historical gate audit must remain closed (exit 2); "
            f"received {audit_process.returncode}: {audit_process.stderr.strip()}"
        )
    audit = json.loads(audit_process.stdout)
    if "NO_VERIFIED_DEVELOPMENT_EVALUATION" not in audit["blockers"]:
        raise ValueError("Historical evaluation was not rejected by the P3 gate")
    write_report(directory / "gate-audit.json", audit)

    summary = {
        "run_id": run_id,
        "purpose": "historical_research_test_only",
        "manifest": str(manifest),
        "manifest_fingerprint_sha256": source["fingerprint_sha256"],
        "manifest_cutoff_session": source["cutoff_session"],
        "code_sha": code_sha,
        "evaluation_type": evaluation["evaluation_type"],
        "development_feature_rows": evaluation["development_feature_rows"],
        "folds": len(evaluation["folds"]),
        "development_baseline_gate": evaluation["development_baseline_gate"],
        "gate_blockers": audit["blockers"],
        "holdout_scored": False,
        "counts_toward_p3_point_in_time_window": False,
        "counts_toward_p3_prospective_confirmation": False,
        "output_directory": str(directory),
    }
    write_report(directory / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--code-sha", required=True)
    parser.add_argument("--actions-dir", type=Path)
    args = parser.parse_args()
    summary = run_rehearsal(args.manifest, args.output_root, args.code_sha,
                            args.actions_dir)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
