"""Small MLflow REST adapter for P3 metrics; model artifacts stay local."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from math import isclose
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class MlflowTrackingError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _millis() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class MlflowTracker:
    def __init__(self, base_url: str, *, timeout: float = 5):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("MLflow tracking URI must be HTTP(S)")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, endpoint: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url}/api/2.0/mlflow/{endpoint}"
        if payload is None:
            request = Request(url)
        else:
            request = Request(
                url, data=json.dumps(payload, allow_nan=False).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            raise MlflowTrackingError(
                "MLflow tracking HTTP error", status_code=error.code,
            ) from None
        except Exception:
            raise MlflowTrackingError("MLflow tracking request failed") from None

    def experiment_id(self, name: str) -> str:
        try:
            result = self._request(
                f"experiments/get-by-name?{urlencode({'experiment_name': name})}"
            )
            return result["experiment"]["experiment_id"]
        except MlflowTrackingError as error:
            if error.status_code != 404:
                raise MlflowTrackingError("MLflow experiment lookup failed") from None
        try:
            return self._request("experiments/create", {"name": name})["experiment_id"]
        except Exception:
            raise MlflowTrackingError("MLflow experiment creation failed") from None

    def verify_candidate_run(
        self, *, run_id: str, version: str, model_type: str, evaluation: dict,
    ) -> None:
        """Read persisted lineage back before linking a local candidate."""
        try:
            run = self._request(f"runs/get?{urlencode({'run_id': run_id})}")["run"]
            info, data = run["info"], run["data"]
            params = {item["key"]: item["value"] for item in data["params"]}
            tags = {item["key"]: item["value"] for item in data["tags"]}
            metrics = {item["key"]: float(item["value"]) for item in data["metrics"]}
            expected = {
                "candidate_version": version,
                "model_type": model_type,
                "dataset_fingerprint_sha256": evaluation["dataset_fingerprint_sha256"],
                "code_sha": evaluation["code_sha"],
                "feature_contract_version": evaluation["feature_contract_version"],
                "holdout_first_session": evaluation["holdout_first_session"],
            }
            if info["run_id"] != run_id or info["status"] != "FINISHED" or any(
                params.get(key) != str(value) for key, value in expected.items()
            ) or any(tags.get(key) != value for key, value in {
                "research_only": "true", "holdout_scored": "false",
                "promotion_eligible": "false",
            }.items()) or any(
                not isclose(
                    metrics.get(f"{model_type}_{name}", float("nan")),
                    float(evaluation["metrics"]["overall"][model_type][name]),
                    rel_tol=1e-10, abs_tol=1e-12,
                ) for name in ("rmse", "mae")
            ):
                raise ValueError("Persisted MLflow lineage mismatch")
        except Exception:
            raise MlflowTrackingError("MLflow run verification failed") from None

    def log_candidate(self, *, version: str, model_type: str, evaluation: dict) -> str:
        experiment = self.experiment_id("P3_price_only_research")
        run_id = None
        try:
            created = self._request("runs/create", {
                "experiment_id": experiment, "run_name": version,
                "start_time": _millis(),
            })
            run_id = created["run"]["info"]["run_id"]
            metrics = []
            now = _millis()
            for name, values in evaluation["metrics"]["overall"].items():
                for metric in ("rmse", "mae"):
                    metrics.append({
                        "key": f"{name}_{metric}", "value": float(values[metric]),
                        "timestamp": now, "step": 0,
                    })
            for fold in evaluation["folds"]:
                metrics.append({
                    "key": f"fold_{fold['fold']}_{model_type}_rmse",
                    "value": float(fold["metrics"][model_type]["rmse"]),
                    "timestamp": now, "step": int(fold["fold"]),
                })
            params = [
                {"key": key, "value": str(value)} for key, value in {
                    "candidate_version": version,
                    "model_type": model_type,
                    "dataset_fingerprint_sha256": evaluation["dataset_fingerprint_sha256"],
                    "code_sha": evaluation["code_sha"],
                    "feature_contract_version": evaluation["feature_contract_version"],
                    "holdout_first_session": evaluation["holdout_first_session"],
                }.items()
            ]
            tags = [
                {"key": "research_only", "value": "true"},
                {"key": "holdout_scored", "value": "false"},
                {"key": "promotion_eligible", "value": "false"},
            ]
            self._request("runs/log-batch", {
                "run_id": run_id, "metrics": metrics,
                "params": params, "tags": tags,
            })
            self._request("runs/update", {
                "run_id": run_id, "status": "FINISHED", "end_time": _millis(),
            })
            self.verify_candidate_run(
                run_id=run_id, version=version, model_type=model_type,
                evaluation=evaluation,
            )
            return run_id
        except Exception:
            if run_id is not None:
                try:
                    self._request("runs/update", {
                        "run_id": run_id, "status": "FAILED", "end_time": _millis(),
                    })
                except Exception:
                    pass
            raise MlflowTrackingError("MLflow candidate logging failed") from None
