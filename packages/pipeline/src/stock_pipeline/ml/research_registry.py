"""Local, fail-closed P3 candidate registry. Never auto-activates a model."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
import tempfile
from uuid import uuid4

import joblib
import numpy
import pandas
import sklearn

from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION
from stock_pipeline.ml.research_evaluation import BASELINE_NAMES
from stock_pipeline.ml.verified_dataset import development_coverage_ready
from stock_pipeline.ml.corporate_actions import load_owner_policy


STATES = ("candidate", "validated", "paper", "champion", "archived")
VERSION_PATTERN = re.compile(r"[a-z0-9_-]{8,100}")
SYMBOL_PATTERN = re.compile(r"[A-Z][A-Z0-9.]{0,9}")


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _replace_json(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False,
        encoding="utf-8",
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _window_verified(audit: dict, *, ready_key: str, suffix_key: str,
                     symbols: list[str], minimum: int) -> bool:
    per_symbol = audit.get("per_symbol", {})
    return audit.get(ready_key) is True and audit.get(
        "required_contiguous_sessions", 0
    ) >= minimum and set(per_symbol) == set(symbols) and all(
        item.get(suffix_key, 0) >= minimum for item in per_symbol.values()
    )


def _prospective_passed(metadata: dict, policy: dict, report: dict) -> bool:
    limits = policy["prospective"]
    ratio = limits.get("max_rmse_ratio")
    if limits["numeric_rmse_limit_approved"] is not True or type(ratio) not in (int, float) or not 0 < ratio <= 1:
        return False
    if report.get("schema") != "p3-prospective-report-v1" or (
        report.get("model_version") != metadata["version"]
        or report.get("training_manifest_sha256") != metadata["dataset_fingerprint_sha256"]
        or report.get("policy_decision_id") != policy["decision_id"]
        or report.get("thresholds_decision_id") != policy.get("thresholds_approval", {}).get("decision_id")
        or report.get("missing_predictions") != []
    ):
        return False
    window = report["window"]
    sessions = [slot["target_session"] for slot in window]
    minimum = limits["minimum_new_labeled_target_sessions"]
    if (len(sessions) != minimum or sessions != sorted(set(sessions))
            or report.get("scored_target_sessions") != sessions
            or set(report["forecast_sha256_by_session"]) != {slot["feature_session"] for slot in window}):
        return False
    frozen = datetime.fromisoformat(report["protocol_frozen_at"])
    now = datetime.now(timezone.utc)
    if frozen.utcoffset() is None or frozen <= datetime.fromisoformat(metadata["created_at"]) or not all(
        frozen < datetime.fromisoformat(slot["target_open"]) < now for slot in window
    ):
        return False
    metrics = report["metrics"]
    scores = [metrics[name]["rmse"] for name in ("candidate", *BASELINE_NAMES)]
    return all(type(score) in (int, float) and isfinite(score) and score >= 0 for score in scores) and (
        scores[0] < ratio * min(scores[1:])
    )


def _review_passed(metadata: dict, policy: dict, approval: dict, history: list[dict]) -> bool:
    release = policy.get("holdout_release", {})
    review = approval.get("evidence", {}).get("model_risk_review", {})
    reviewer = release.get("independent_reviewer")
    earlier_approvers = {entry["approval"]["approver"].strip().casefold() for entry in history}
    return bool(
        policy["monitoring_alert_limits_approved"] is True
        and policy["holdout_release_approved"] is True
        and release.get("decision_id")
        and release.get("model_version") == metadata["version"]
        and release.get("holdout_manifest_sha256") == metadata["dataset_fingerprint_sha256"]
        and reviewer and reviewer == approval["approver"]
        and reviewer.strip().casefold() not in earlier_approvers
        and review.get("holdout_release_decision_id") == release["decision_id"]
        and review.get("model_version") == metadata["version"]
        and review.get("holdout_manifest_sha256") == metadata["dataset_fingerprint_sha256"]
        and re.fullmatch(r"[0-9a-f]{64}", review.get("review_report_sha256", ""))
        and review.get("outcome") == "pass"
    )


class ResearchRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _directory(self, version: str) -> Path:
        if not VERSION_PATTERN.fullmatch(version):
            raise ValueError("Invalid model version")
        return self.root / version

    def create_candidate(
        self, *, model_type: str, models: dict, evaluation: dict,
        feature_contract: dict, runtime_lock: str,
    ) -> str:
        if model_type not in {"ridge", "random_forest"}:
            raise ValueError("Unsupported P3 candidate model")
        if evaluation.get("holdout_scored") is not False or evaluation.get(
            "promotion_eligible"
        ) is not False:
            raise ValueError("Candidate must be based on sealed development evaluation")
        if feature_contract.get("version") != FEATURE_CONTRACT_VERSION or tuple(
            feature["name"] for feature in feature_contract["features"]
        ) != FEATURE_COLUMNS:
            raise ValueError("Feature contract differs from P3 implementation")
        if not models or set(models) != set(evaluation["symbols"]):
            raise ValueError("Model universe differs from evaluation")
        if any(not SYMBOL_PATTERN.fullmatch(symbol) for symbol in models):
            raise ValueError("Invalid candidate symbol")
        if not re.fullmatch(r"[0-9a-f]{40}", evaluation.get("code_sha", "")):
            raise ValueError("Candidate requires exact code SHA")
        self.root.mkdir(parents=True, exist_ok=True)
        version = f"p3_{model_type}_{uuid4().hex[:16]}"
        destination = self._directory(version)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".candidate-") as staging:
            stage = Path(staging)
            model_files = {}
            for symbol, model in sorted(models.items()):
                filename = f"{symbol}.joblib"
                path = stage / filename
                joblib.dump(model, path, compress=3)
                model_files[symbol] = {"file": filename, "sha256": _digest(path)}
            _write_json(stage / "evaluation.json", evaluation)
            _write_json(stage / "feature_contract.json", feature_contract)
            verified = evaluation.get("evaluation_type") == "verified_point_in_time_development"
            _write_json(stage / "model_card.json", {
                "model_type": model_type,
                "intended_use": "EOD research candidate; no signal publication",
                "universe": sorted(models),
                "development_validation_first_session": evaluation["folds"][0]["validation_first_session"],
                "development_validation_last_session": evaluation["folds"][-1]["validation_last_session"],
                "holdout_first_session": evaluation["holdout_first_session"],
                "performance": evaluation["metrics"]["overall"][model_type],
                "calibration_diagnostic": evaluation.get(
                    "calibration_diagnostic", {}
                ).get(model_type),
                "point_in_time_window_ready": evaluation.get(
                    "point_in_time_audit", {}
                ).get("point_in_time_window_ready", False),
                "corporate_action_window_ready": evaluation.get(
                    "corporate_action_audit", {}
                ).get("action_window_ready", False),
                "baseline_gate": evaluation["development_baseline_gate"][model_type],
                "monitoring_thresholds": None,
                "limitations": (
                    ([] if verified else ["historical point-in-time availability unproved",
                                           "corporate-action observations unproved"])
                    + ["prospective confirmation pending", "holdout sealed",
                       "not approved for investment decisions"]
                ),
            })
            (stage / "requirements-ml-p3.lock").write_text(runtime_lock)
            checksums = {
                name: _digest(stage / name)
                for name in ("evaluation.json", "feature_contract.json",
                             "model_card.json", "requirements-ml-p3.lock")
            }
            metadata = {
                "version": version, "model_type": model_type,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "features": list(FEATURE_COLUMNS),
                "dataset_fingerprint_sha256": evaluation["dataset_fingerprint_sha256"],
                "code_sha": evaluation["code_sha"],
                "symbols": sorted(models), "files": model_files,
                "supporting_files_sha256": checksums,
                "runtime": {
                    "python": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "numpy": numpy.__version__, "pandas": pandas.__version__,
                    "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
                },
                "created_at": datetime.now(timezone.utc).isoformat(),
                "intended_use": "retrospective research candidate only",
                "limitations": ["historical availability unproved", "holdout sealed",
                                "not approved for signals or trading"],
            }
            _write_json(stage / "metadata.json", metadata)
            _write_json(stage / "status.json", {
                "state": "candidate", "history": [], "tracking_run_id": None,
            })
            os.rename(stage, destination)
        return version

    def inspect(self, version: str) -> tuple[dict, dict, dict]:
        directory = self._directory(version)
        if not directory.is_dir() or directory.is_symlink():
            raise FileNotFoundError("Candidate version not found")
        metadata = json.loads((directory / "metadata.json").read_text())
        status = json.loads((directory / "status.json").read_text())
        evaluation_path = directory / "evaluation.json"
        for name, digest in metadata["supporting_files_sha256"].items():
            path = directory / name
            if path.is_symlink() or _digest(path) != digest:
                raise ValueError("Candidate support-file checksum failed")
        for symbol, entry in metadata["files"].items():
            if not SYMBOL_PATTERN.fullmatch(symbol) or entry["file"] != f"{symbol}.joblib":
                raise ValueError("Invalid candidate model path")
            path = directory / entry["file"]
            if path.is_symlink() or _digest(path) != entry["sha256"]:
                raise ValueError("Candidate model checksum failed")
        evaluation = json.loads(evaluation_path.read_text())
        if metadata["version"] != version or metadata["code_sha"] != evaluation["code_sha"]:
            raise ValueError("Candidate lineage mismatch")
        return metadata, status, evaluation

    def attach_tracking(self, version: str, run_id: str) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Invalid MLflow run ID")
        _, status, _ = self.inspect(version)
        if status["state"] != "candidate":
            raise ValueError("Tracking can only be linked to a candidate")
        if status.get("tracking_run_id") not in (None, run_id):
            raise ValueError("Candidate already has a different MLflow run")
        status["tracking_run_id"] = run_id
        _replace_json(self._directory(version) / "status.json", status)

    def transition(self, version: str, target: str, approval: dict) -> None:
        metadata, status, evaluation = self.inspect(version)
        current = status["state"]
        if target not in STATES or (current, target) not in {
            ("candidate", "validated"), ("validated", "paper"),
            ("paper", "champion"), ("champion", "archived"),
        }:
            raise ValueError("Invalid candidate state transition")
        if not approval.get("approver") or not approval.get("decision_id"):
            raise ValueError("Approval needs an approver and decision ID")
        evidence = approval.get("evidence", {})
        if target == "validated":
            policy = load_owner_policy()
            gate = evaluation["development_baseline_gate"][metadata["model_type"]]
            minimum = policy["quality"]["minimum_contiguous_point_in_time_sessions"]
            if not status.get("tracking_run_id") or evaluation.get(
                "evaluation_type"
            ) != "verified_point_in_time_development" or not evaluation.get(
                "action_filter_applied"
            ) or not development_coverage_ready(evaluation, metadata["symbols"], minimum) or (
                evaluation.get("availability_mode") != "point_in_time"
            ) or not _window_verified(
                evaluation.get("point_in_time_audit", {}),
                ready_key="point_in_time_window_ready",
                suffix_key="latest_contiguous_eligible_sessions",
                symbols=metadata["symbols"], minimum=minimum,
            ) or not _window_verified(
                evaluation.get("corporate_action_audit", {}),
                ready_key="action_window_ready",
                suffix_key="latest_contiguous_action_observed_sessions",
                symbols=metadata["symbols"], minimum=minimum,
            ) or evaluation.get("corporate_action_audit", {}).get(
                "decision_id"
            ) != policy["decision_id"] or len(evaluation.get("folds", [])) != policy[
                "development"
            ]["required_purged_folds"] or not gate["beats_best_baseline_all_folds"] or not all(
                evidence.get(key) is True for key in (
                    "point_in_time_data_verified", "corporate_action_policy_approved",
                    "quality_thresholds_approved",
                )
            ):
                raise ValueError("Development performance or data approval gate failed")
        if target == "paper" and not _prospective_passed(
            metadata, load_owner_policy(), evidence.get("prospective_report", {}),
        ):
            raise ValueError("Prospective confirmation gate failed")
        if target == "champion" and not _review_passed(
            metadata, load_owner_policy(), approval, status["history"],
        ):
            raise ValueError("Model risk review gate failed")
        if target == "archived" and self.champion_version(optional=True) == version:
            raise ValueError("Activate another champion before archiving the current one")
        status["history"].append({
            "from": current, "to": target, "approval": approval,
            "at": datetime.now(timezone.utc).isoformat(),
        })
        status["state"] = target
        _replace_json(self._directory(version) / "status.json", status)
        if target == "champion":
            previous = self.champion_version(optional=True)
            _replace_json(self.root / "champion.json", {
                "version": version, "previous_version": previous,
            })

    def champion_version(self, *, optional: bool = False) -> str | None:
        path = self.root / "champion.json"
        if not path.exists():
            if optional:
                return None
            raise FileNotFoundError("No approved P3 champion")
        return json.loads(path.read_text())["version"]

    def load_champion(self, symbol: str):
        version = self.champion_version()
        metadata, status, _ = self.inspect(version)
        if status["state"] != "champion" or symbol not in metadata["files"]:
            raise ValueError("No approved champion for symbol")
        return self.load_model(version, symbol, metadata), metadata

    def load_model(self, version: str, symbol: str, metadata: dict):
        """Read a model from a bundle already checked by inspect()."""
        expected = metadata["runtime"]
        actual = {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
        }
        if expected != actual:
            raise ValueError("Model runtime differs from its locked training runtime")
        # joblib uses pickle: only owner-controlled local bundles checked above.
        return joblib.load(self._directory(version) / metadata["files"][symbol]["file"])

    def rollback_champion(self, approval: dict) -> str:
        if not approval.get("approver") or not approval.get("decision_id"):
            raise ValueError("Rollback needs an approver and decision ID")
        pointer = json.loads((self.root / "champion.json").read_text())
        previous = pointer.get("previous_version")
        if not previous:
            raise ValueError("No previous champion to restore")
        _, status, _ = self.inspect(previous)
        if status["state"] not in {"champion", "archived"}:
            raise ValueError("Previous version is not an approved champion")
        _replace_json(self.root / "champion.json", {
            "version": previous, "previous_version": pointer["version"],
            "rollback_approval": approval,
        })
        return previous
