"""P3 candidate governance and fail-closed inference checks."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stock_pipeline.cli.inference import run_inference
from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS, load_feature_contract
from stock_pipeline.ml.research_registry import ResearchRegistry
from stock_pipeline.ml.corporate_actions import load_owner_policy


def _evaluation(*, point_in_time=False):
    return {
        "evaluation_type": (
            "verified_point_in_time_development" if point_in_time
            else "retrospective_development_only"
        ),
        "availability_mode": "point_in_time" if point_in_time else "retrieval_time",
        "action_filter_applied": point_in_time,
        "verified_development_sessions": 30 if point_in_time else 0,
        "verified_development_sessions_per_symbol": {"AAA": 30 if point_in_time else 0},
        "point_in_time_audit": {
            "point_in_time_window_ready": point_in_time,
            "required_contiguous_sessions": 30,
            "per_symbol": {"AAA": {"latest_contiguous_eligible_sessions": (
                30 if point_in_time else 0
            )}},
        },
        "corporate_action_audit": {
            "action_window_ready": point_in_time,
            "decision_id": "P3-OWNER-2026-12-02-01",
            "required_contiguous_sessions": 30,
            "per_symbol": {"AAA": {"latest_contiguous_action_observed_sessions": (
                30 if point_in_time else 0
            )}},
        },
        "holdout_scored": False, "promotion_eligible": False,
        "code_sha": "a" * 40, "dataset_fingerprint_sha256": "b" * 64,
        "symbols": ["AAA"], "holdout_first_session": "2026-10-16",
        "folds": [{"validation_first_session": "2026-02-01",
                   "validation_last_session": "2026-03-01"} for _ in range(5)],
        "metrics": {"overall": {"ridge": {"rmse": 0.01, "mae": 0.008}}},
        "development_baseline_gate": {
            "ridge": {"beats_best_baseline_all_folds": point_in_time,
                      "folds_beating_best_baseline": 1 if point_in_time else 0},
        },
    }


def _model():
    return Ridge().fit(np.array([[0.0], [1.0], [2.0]]), [0.0, 1.0, 2.0])


def _candidate(registry, *, point_in_time=False):
    return registry.create_candidate(
        model_type="ridge", models={"AAA": _model()},
        evaluation=_evaluation(point_in_time=point_in_time),
        feature_contract=load_feature_contract(),
        runtime_lock="scikit-learn==1.7.2\n",
    )


def _approval(**evidence):
    return {"approver": "risk-owner-fixture", "decision_id": "test-approval",
            "evidence": evidence}


def test_retrospective_candidate_is_immutable_and_cannot_activate(tmp_path):
    registry = ResearchRegistry(tmp_path / "registry")
    version = _candidate(registry)
    metadata, status, report = registry.inspect(version)
    assert status["state"] == "candidate"
    assert metadata["code_sha"] == "a" * 40
    assert report["holdout_scored"] is False
    assert (registry.root / version / "model_card.json").exists()
    assert not (registry.root / "champion.json").exists()
    with pytest.raises(ValueError, match="gate failed"):
        registry.transition(version, "validated", _approval(
            point_in_time_data_verified=True,
            corporate_action_policy_approved=True,
            quality_thresholds_approved=True,
        ))
    with pytest.raises(FileNotFoundError, match="champion"):
        registry.load_champion("AAA")
    model_file = registry.root / version / "AAA.joblib"
    model_file.write_bytes(model_file.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        registry.inspect(version)


def _future_release_policy(monkeypatch):
    policy = load_owner_policy()
    policy["prospective"]["numeric_rmse_limit_approved"] = True
    policy["prospective"]["max_rmse_ratio"] = 1.0
    policy["monitoring_alert_limits_approved"] = True
    policy["holdout_release_approved"] = True
    monkeypatch.setattr("stock_pipeline.ml.research_registry.load_owner_policy", lambda: policy)
    return policy


def _independent_review(policy, version):
    policy["holdout_release"] = {
        "decision_id": "release-fixture", "model_version": version,
        "holdout_manifest_sha256": "b" * 64, "independent_reviewer": "reviewer-fixture",
    }
    return {
        "approver": "reviewer-fixture", "decision_id": "review-fixture",
        "evidence": {"model_risk_review": {
            "holdout_release_decision_id": "release-fixture", "model_version": version,
            "holdout_manifest_sha256": "b" * 64, "outcome": "pass",
            "review_report_sha256": "e" * 64,
        }},
    }


def _confirmation(registry, version):
    metadata, _, _ = registry.inspect(version)
    frozen = datetime.now(timezone.utc) - timedelta(days=60)
    metadata["created_at"] = (frozen - timedelta(days=1)).isoformat()
    path = registry.root / version / "metadata.json"
    path.write_text(json.dumps(metadata))
    window = [{"feature_session": (frozen + timedelta(days=n)).date().isoformat(),
               "target_session": (frozen + timedelta(days=n + 1)).date().isoformat(),
               "target_open": (frozen + timedelta(days=n + 1)).isoformat()}
              for n in range(30)]
    return {
        "schema": "p3-prospective-report-v1", "model_version": version,
        "training_manifest_sha256": metadata["dataset_fingerprint_sha256"],
        "policy_decision_id": load_owner_policy()["decision_id"], "missing_predictions": [],
        "thresholds_decision_id": load_owner_policy()["thresholds_approval"]["decision_id"],
        "window": window, "protocol_frozen_at": frozen.isoformat(),
        "scored_target_sessions": [slot["target_session"] for slot in window],
        "forecast_sha256_by_session": {slot["feature_session"]: "d" * 64 for slot in window},
        "metrics": {"candidate": {"rmse": 0.01}, "zero_return": {"rmse": 0.02},
                    "previous_close": {"rmse": 0.02}, "moving_average_5": {"rmse": 0.03}},
    }


def test_pending_owner_limits_block_paper_and_champion(tmp_path, monkeypatch):
    policy = load_owner_policy()
    policy["prospective"]["numeric_rmse_limit_approved"] = False
    monkeypatch.setattr("stock_pipeline.ml.research_registry.load_owner_policy", lambda: policy)
    registry = ResearchRegistry(tmp_path / "registry")
    version = _candidate(registry, point_in_time=True)
    registry.attach_tracking(version, "c" * 32)
    registry.transition(version, "validated", _approval(
        point_in_time_data_verified=True, corporate_action_policy_approved=True,
        quality_thresholds_approved=True,
    ))
    with pytest.raises(ValueError, match="Prospective"):
        registry.transition(version, "paper", _approval(prospective_report=_confirmation(registry, version)))
    assert registry.inspect(version)[1]["state"] == "validated"
    assert registry.champion_version(optional=True) is None


def test_approved_state_path_and_one_step_pointer_rollback(tmp_path, monkeypatch):
    policy = _future_release_policy(monkeypatch)
    registry = ResearchRegistry(tmp_path / "registry")
    versions = []
    for _ in range(2):
        version = _candidate(registry, point_in_time=True)
        registry.attach_tracking(version, "c" * 32)
        registry.transition(version, "validated", _approval(
            point_in_time_data_verified=True,
            corporate_action_policy_approved=True,
            quality_thresholds_approved=True,
        ))
        with pytest.raises(ValueError, match="Prospective"):
            registry.transition(version, "paper", _approval())
        report = _confirmation(registry, version)
        with pytest.raises(ValueError, match="Prospective"):
            registry.transition(version, "paper", _approval(prospective_report={
                **report, "scored_target_sessions": report["scored_target_sessions"][:-1],
            }))
        registry.transition(version, "paper", _approval(prospective_report=report))
        with pytest.raises(ValueError, match="risk review"):
            registry.transition(version, "champion", _approval())
        registry.transition(version, "champion", _independent_review(policy, version))
        versions.append(version)
    assert registry.champion_version() == versions[1]
    model, metadata = registry.load_champion("AAA")
    assert metadata["version"] == versions[1]
    assert model.predict(np.array([[1.0]])).tolist() == pytest.approx([1.0])
    assert registry.rollback_champion(_approval()) == versions[0]
    assert registry.champion_version() == versions[0]


def test_inference_requires_champion_and_p4_publication_gate(tmp_path, monkeypatch):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("Gold must not be read without an approved champion")

    monkeypatch.setattr("stock_pipeline.cli.inference.load_latest_data", unexpected_read)
    cutoff = datetime(2026, 11, 30, tzinfo=timezone.utc)
    blocked = run_inference(
        save_predictions=True, as_of_session="2026-11-27",
        availability_cutoff=cutoff, registry_dir=tmp_path,
    )
    assert blocked["status"] == "failed"
    assert "P4 publication gate" in blocked["error"]
    research = run_inference(
        save_predictions=False, as_of_session="2026-11-27",
        availability_cutoff=cutoff, registry_dir=tmp_path,
    )
    assert research["status"] == "failed"
    assert "champion" in research["error"]
    assert research["predictions"] == []


def test_approved_research_prediction_has_gold_and_model_lineage(tmp_path, monkeypatch):
    policy = _future_release_policy(monkeypatch)
    registry = ResearchRegistry(tmp_path / "registry")
    model = make_pipeline(StandardScaler(), Ridge()).fit(
        pd.DataFrame(np.ones((3, 7)) + np.arange(3)[:, None],
                     columns=list(FEATURE_COLUMNS)),
        [0.0, 0.01, 0.02],
    )
    version = registry.create_candidate(
        model_type="ridge", models={"AAA": model},
        evaluation=_evaluation(point_in_time=True),
        feature_contract=load_feature_contract(), runtime_lock="scikit-learn==1.7.2\n",
    )
    registry.attach_tracking(version, "c" * 32)
    registry.transition(version, "validated", _approval(
        point_in_time_data_verified=True, corporate_action_policy_approved=True,
        quality_thresholds_approved=True,
    ))
    registry.transition(version, "paper", _approval(prospective_report=_confirmation(registry, version)))
    registry.transition(version, "champion", _independent_review(policy, version))
    dates = pd.date_range("2026-11-02", periods=20, freq="B", tz="UTC")
    history = pd.DataFrame({
        "ticker": ["AAA"] * len(dates), "date": dates,
        "close": [100 + n for n in range(len(dates))],
        "event_id": [f"event-{n}" for n in range(len(dates))],
        "quality_run_id": ["quality-fixture"] * len(dates),
    })

    def fake_gold(tickers, *, as_of_session, availability_cutoff):
        assert tickers == ["AAA"]
        assert as_of_session == dates[-1].date().isoformat()
        return history

    monkeypatch.setattr("stock_pipeline.cli.inference.load_latest_data", fake_gold)
    result = run_inference(
        tickers=["AAA"], model_type="ridge", save_predictions=False,
        as_of_session=dates[-1].date().isoformat(),
        availability_cutoff=datetime(2026, 12, 1, tzinfo=timezone.utc),
        registry_dir=registry.root,
    )
    assert result["status"] == "success"
    assert result["predictions_saved"] == 0
    prediction = result["predictions"][0]
    assert prediction["gold_event_id"] == "event-19"
    assert prediction["model_version"] == version
    assert prediction["dataset_fingerprint_sha256"] == "b" * 64
    assert prediction["feature_contract_version"] == load_feature_contract()["version"]
    assert prediction["research_only"] is True
