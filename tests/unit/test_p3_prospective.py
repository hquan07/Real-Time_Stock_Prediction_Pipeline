"""Exercise registered dates, time ordering and scoring on matched label rows."""

from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import exchange_calendars as xcals
import pandas as pd
import pytest

from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, load_owner_policy


def test_prospective_score_requires_forecasts_that_precede_the_target(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    prospective = import_module("p3_prospective")
    class ScoreClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 3, tzinfo=timezone.utc)

    monkeypatch.setattr(prospective, "datetime", ScoreClock)
    now = datetime(2026, 11, 26, 23, tzinfo=timezone.utc)
    slot, = prospective._window(now, 1)
    assert slot["target_session"] == "2026-11-27"
    assert slot["feature_session"] == "2026-11-25"
    protocol = {"window": [slot], "frozen_at": now.isoformat(),
                "policy_decision_id": load_owner_policy()["decision_id"],
                "thresholds_decision_id": load_owner_policy()["thresholds_approval"]["decision_id"]}
    calendar = xcals.get_calendar("XNYS")
    first = calendar.sessions_window(slot["feature_session"], -11)[0]
    last = calendar.next_session(slot["target_session"])
    dates = calendar.sessions_in_range(first, last).tz_localize("UTC")
    frame = pd.DataFrame({"ticker": "AAA", "date": dates,
                          "event_id": [str(i) for i in range(len(dates))],
                          "quality_run_id": "quality", "close": range(100, 100 + len(dates)),
                          "as_of_time": dates + pd.Timedelta(hours=21),
                          "quality_finished_at": dates + pd.Timedelta(hours=21)})
    observed = "2026-12-02T00:00:00+00:00"
    monkeypatch.setattr(prospective, "load_manifest", lambda path: (
        {"snapshot_at": observed, "fingerprint_sha256": "test-labels"}, frame,
    ))
    actions = tmp_path / "actions"
    for bar in frame.itertuples():
        day = bar.date.date().isoformat()
        prospective.write_report(actions / f"{day}.json", {
            "schema": ACTION_SCHEMA, "policy_version": load_owner_policy()["version"],
            "session": day, "source": "yfinance", "source_library_version": "fixture",
            "observed_at": (bar.as_of_time + pd.Timedelta(minutes=15)).isoformat(),
            "rows": [{"symbol": "AAA", "event_id": bar.event_id, "quality_run_id": "quality",
                      "dividend": 0, "split_ratio": 0, "bar_match_verified": True}],
        })
    args = SimpleNamespace(directory=tmp_path, manifest=None, actions_dir=actions)
    model = {"symbols": ["AAA"], "version": "fixture", "dataset_fingerprint_sha256": "train"}
    missing = prospective.score(args, model, protocol, "protocol-digest")
    assert missing["missing_predictions"] == [{"session": slot["feature_session"], "ticker": "AAA"}]
    feature = frame.loc[frame.date == pd.Timestamp(slot["feature_session"], tz="UTC")].iloc[0]
    path = tmp_path / f"forecast-{slot['feature_session']}.json"
    payload = {**slot, "protocol_sha256": "protocol-digest", "captured_at": slot["target_open"],
               "rows": [{"ticker": "AAA", "event_id": feature.event_id, "quality_run_id": "quality",
                         "forecast": 0.01, "baselines": dict.fromkeys(prospective.BASELINE_NAMES, 0.0)}]}
    prospective.write_report(path, payload)
    with pytest.raises(ValueError, match="timing"):
        prospective.score(args, model, protocol, "protocol-digest")
    path.unlink()

    class CaptureClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    with monkeypatch.context() as capture_mock:
        capture_mock.setattr(prospective, "datetime", CaptureClock)
        capture_mock.setattr(prospective, "load_manifest", lambda path: ({
            "snapshot_at": now.isoformat(), "fingerprint_sha256": "test-features",
            "cutoff_session": slot["feature_session"], "symbols": ["AAA"],
        }, frame.loc[frame["date"] <= feature.date]))
        registry = SimpleNamespace(load_model=lambda *unused: SimpleNamespace(predict=lambda rows: [0.01]))
        args.session = slot["feature_session"]
        prospective.capture(args, registry, model, protocol, "protocol-digest")
    report = prospective.score(args, model, protocol, "protocol-digest")
    assert report["scored_target_sessions"] == [slot["target_session"]]
    assert report["metrics"]["candidate"]["rmse"] < report["metrics"]["zero_return"]["rmse"]
