"""MLflow tracking records research metrics without registering a model."""

import pytest

from stock_pipeline.ml.mlflow_tracking import MlflowTracker, MlflowTrackingError


def _evaluation():
    return {
        "dataset_fingerprint_sha256": "b" * 64,
        "code_sha": "a" * 40,
        "feature_contract_version": "p3-price-only-features-v1",
        "holdout_first_session": "2026-10-16",
        "metrics": {"overall": {
            "ridge": {"rmse": 0.02, "mae": 0.01},
            "zero_return": {"rmse": 0.01, "mae": 0.008},
        }},
        "folds": [{"fold": 1, "metrics": {"ridge": {"rmse": 0.02}}}],
    }


def test_tracker_logs_lineage_metrics_and_research_tags(monkeypatch):
    tracker = MlflowTracker("http://mlflow:5000")
    calls = []

    def fake_request(endpoint, payload=None):
        calls.append((endpoint, payload))
        if endpoint.startswith("experiments/get-by-name"):
            return {"experiment": {"experiment_id": "7"}}
        if endpoint == "runs/create":
            return {"run": {"info": {"run_id": "c" * 32}}}
        if endpoint.startswith("runs/get?"):
            return {"run": {
                "info": {"run_id": "c" * 32, "status": "FINISHED"},
                "data": {
                    "params": nonlocal_batch[0]["params"],
                    "tags": nonlocal_batch[0]["tags"],
                    "metrics": nonlocal_batch[0]["metrics"],
                },
            }}
        if endpoint == "runs/log-batch":
            nonlocal_batch[0] = payload
        return {}

    nonlocal_batch = [None]

    monkeypatch.setattr(tracker, "_request", fake_request)
    run_id = tracker.log_candidate(
        version="p3_ridge_fixture", model_type="ridge", evaluation=_evaluation(),
    )
    assert run_id == "c" * 32
    batch = next(payload for endpoint, payload in calls if endpoint == "runs/log-batch")
    assert {entry["key"] for entry in batch["metrics"]} == {
        "ridge_rmse", "ridge_mae", "zero_return_rmse", "zero_return_mae",
        "fold_1_ridge_rmse",
    }
    assert {entry["key"]: entry["value"] for entry in batch["tags"]}[
        "holdout_scored"
    ] == "false"
    assert calls[-2][0] == "runs/update"
    assert calls[-2][1]["status"] == "FINISHED"
    assert calls[-1][0].startswith("runs/get?")


def test_tracker_marks_partial_run_failed(monkeypatch):
    tracker = MlflowTracker("http://mlflow:5000")
    calls = []

    def fake_request(endpoint, payload=None):
        calls.append((endpoint, payload))
        if endpoint.startswith("experiments/get-by-name"):
            return {"experiment": {"experiment_id": "7"}}
        if endpoint == "runs/create":
            return {"run": {"info": {"run_id": "d" * 32}}}
        if endpoint == "runs/log-batch":
            raise MlflowTrackingError("fixture failure")
        return {}

    monkeypatch.setattr(tracker, "_request", fake_request)
    with pytest.raises(MlflowTrackingError, match="candidate logging failed"):
        tracker.log_candidate(
            version="p3_ridge_fixture", model_type="ridge", evaluation=_evaluation(),
        )
    assert calls[-1][0] == "runs/update"
    assert calls[-1][1]["status"] == "FAILED"


def test_tracker_rejects_persisted_run_with_different_lineage(monkeypatch):
    tracker = MlflowTracker("http://mlflow:5000")

    def fake_request(endpoint, payload=None):
        if endpoint.startswith("runs/get?"):
            return {"run": {
                "info": {"run_id": "e" * 32, "status": "FINISHED"},
                "data": {"params": [], "tags": [], "metrics": []},
            }}
        raise AssertionError("Only persisted run lookup is expected")

    monkeypatch.setattr(tracker, "_request", fake_request)
    with pytest.raises(MlflowTrackingError, match="verification failed"):
        tracker.verify_candidate_run(
            run_id="e" * 32, version="p3_ridge_fixture",
            model_type="ridge", evaluation=_evaluation(),
        )
