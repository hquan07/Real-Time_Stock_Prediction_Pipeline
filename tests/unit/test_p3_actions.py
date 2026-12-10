"""Corporate-action snapshots must be timely, complete and Gold-matched."""

import json

import exchange_calendars as xcals
import pandas as pd
import pytest

from stock_pipeline.ml.corporate_actions import audit_action_snapshots


def _fixture(tmp_path, *, action_index=None, missing_index=None):
    dates = xcals.get_calendar("XNYS").sessions_window("2026-01-05", 20).tz_localize("UTC")
    frame = pd.DataFrame([
        {"ticker": symbol, "date": date,
         "as_of_time": date + pd.Timedelta(hours=20),
         "quality_finished_at": date + pd.Timedelta(hours=19),
         "event_id": f"{symbol}-{index}",
         "quality_run_id": f"run-{index}"}
        for symbol in ("AAA", "BBB") for index, date in enumerate(dates)
    ])
    for index, date in enumerate(dates):
        if index == missing_index:
            continue
        session = date.date().isoformat()
        rows = [{
            "symbol": symbol, "event_id": f"{symbol}-{index}",
            "quality_run_id": f"run-{index}",
            "dividend": 0.5 if symbol == "AAA" and index == action_index else 0,
            "split_ratio": 0,
            "bar_match_verified": True,
        } for symbol in ("AAA", "BBB")]
        (tmp_path / f"{session}.json").write_text(json.dumps({
            "schema": "p3-yfinance-actions-v1",
            "policy_version": "p3-eod-research-policy-v1",
            "source": "yfinance", "source_library_version": "test-fixture",
            "session": session,
            "observed_at": (date + pd.Timedelta(hours=21)).isoformat(),
            "rows": rows,
        }))
    return frame


def test_clean_action_window_needs_timely_complete_attestations(tmp_path):
    frame = _fixture(tmp_path)
    report = audit_action_snapshots(
        frame, directory=tmp_path, symbols=["AAA", "BBB"], required_sessions=3,
    )
    assert report["action_window_ready"] is True
    assert report["per_symbol"]["AAA"]["latest_contiguous_action_clean_sessions"] >= 3
    assert report["holdout_labels_scored"] is False


def test_known_action_preserves_coverage_but_missing_snapshot_breaks_it(tmp_path):
    frame = _fixture(tmp_path, action_index=15)
    report = audit_action_snapshots(
        frame, directory=tmp_path, symbols=["AAA", "BBB"], required_sessions=3,
    )
    assert report["action_window_ready"] is True
    assert report["per_symbol"]["AAA"]["latest_contiguous_action_clean_sessions"] == 0

    missing = tmp_path / "other"
    missing.mkdir()
    frame = _fixture(missing, missing_index=17)
    blocked = audit_action_snapshots(
        frame, directory=missing, symbols=["AAA", "BBB"], required_sessions=3,
    )
    assert blocked["action_window_ready"] is False


def test_action_snapshot_must_match_gold_event(tmp_path):
    frame = _fixture(tmp_path)
    with pytest.raises(ValueError, match="newer than frozen"):
        audit_action_snapshots(
            frame, directory=tmp_path, symbols=["AAA", "BBB"],
            required_sessions=3, snapshot_at="2026-01-01T00:00:00+00:00",
        )
    path = tmp_path / "2026-01-05.json"
    payload = json.loads(path.read_text())
    payload["rows"][0]["event_id"] = "different"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="lineage"):
        audit_action_snapshots(
            frame, directory=tmp_path, symbols=["AAA", "BBB"], required_sessions=3,
        )


def test_action_observation_cannot_predate_approved_gold(tmp_path):
    frame = _fixture(tmp_path)
    path = tmp_path / "2026-01-05.json"
    payload = json.loads(path.read_text())
    payload["observed_at"] = "2026-01-05T18:00:00+00:00"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="predates quality-approved Gold"):
        audit_action_snapshots(
            frame, directory=tmp_path, symbols=["AAA", "BBB"], required_sessions=3,
        )


def test_action_excludes_previous_label_and_ten_following_features(tmp_path):
    frame = _fixture(tmp_path, action_index=15)
    report = audit_action_snapshots(
        frame, directory=tmp_path, symbols=["AAA", "BBB"], required_sessions=1,
    )
    sessions = report["per_symbol"]["AAA"]["eligible_feature_sessions"]
    dates = sorted(frame.loc[frame["ticker"] == "AAA", "date"].dt.date.astype(str))
    assert dates[14] not in sessions  # Its label reaches the action session.
    assert all(date not in sessions for date in dates[15:])
    assert dates[13] in sessions
