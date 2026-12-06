"""Live EOD collection must preserve the point-in-time evidence boundary."""

from datetime import date, datetime, timezone
import json

import pytest

from scripts import p3_capture_actions, p3_collect_eod


def test_action_capture_refuses_late_observation(monkeypatch, tmp_path):
    class LateClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(p3_capture_actions, "datetime", LateClock)
    monkeypatch.setattr(p3_capture_actions, "expected_eod_session",
                        lambda now: date(2026, 12, 4))
    monkeypatch.setattr(p3_capture_actions, "approved_gold",
                        lambda *args: pytest.fail("late capture queried Gold"))
    with pytest.raises(ValueError, match="past the next XNYS open"):
        p3_capture_actions.capture_session(date(2026, 12, 4), tmp_path)
    assert not list(tmp_path.iterdir())


def test_collector_never_publishes_across_missing_gold(monkeypatch, tmp_path):
    monkeypatch.setattr(p3_collect_eod, "expected_eod_session",
                        lambda now: date(2026, 12, 4))
    monkeypatch.setattr(p3_collect_eod, "get_ticker_list", lambda: ["AAPL"])
    monkeypatch.setattr(p3_collect_eod, "approved_gold",
                        lambda *args: (_ for _ in ()).throw(ValueError("missing Gold")))
    monkeypatch.setattr(p3_collect_eod, "publish_latest",
                        lambda *args: pytest.fail("published across missing Gold"))
    with pytest.raises(ValueError, match="missing Gold"):
        p3_collect_eod.collect_once(tmp_path)


def test_existing_snapshot_must_match_gold_lineage(tmp_path):
    session = date(2026, 12, 4)
    path = tmp_path / "2026-12-04.json"
    path.write_text(json.dumps({
        "schema": "p3-yfinance-actions-v1",
        "policy_version": "p3-eod-research-policy-v1",
        "session": session.isoformat(), "source": "yfinance",
        "source_library_version": "0.2.66",
        "observed_at": "2026-12-06T02:29:25+00:00",
        "rows": [{"symbol": "AAPL", "event_id": "wrong",
                  "quality_run_id": "run", "bar_match_verified": True}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="lineage"):
        p3_collect_eod.verify_existing(
            path, session, {"AAPL": {"event_id": "right", "quality_run_id": "run"}},
            datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc),
        )


def test_evidence_only_waits_for_airflow_without_publishing(monkeypatch, tmp_path):
    current = date(2026, 12, 4)
    monkeypatch.setattr(p3_collect_eod, "expected_eod_session", lambda now: current)
    monkeypatch.setattr(p3_collect_eod, "get_ticker_list", lambda: ["AAPL"])

    def gold(session, symbols):
        if session == current:
            raise ValueError("Incomplete Gold")
        return {"AAPL": {}}

    monkeypatch.setattr(p3_collect_eod, "approved_gold", gold)
    monkeypatch.setattr(p3_collect_eod, "publish_latest", lambda *args: pytest.fail("collector published"))
    assert p3_collect_eod.collect_once(tmp_path, allow_publish=False)["status"] == "awaiting_gold"


def test_collector_waits_for_quality_before_action_capture(monkeypatch, tmp_path):
    class CollectionClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc)

    calls = []
    session = date(2026, 12, 4)
    monkeypatch.setattr(p3_collect_eod, "datetime", CollectionClock)
    monkeypatch.setattr(p3_collect_eod, "expected_eod_session", lambda now: session)
    monkeypatch.setattr(p3_collect_eod, "get_ticker_list", lambda: ["AAPL"])

    def gold(day, symbols):
        calls.append(("gold", day))
        if day == session and ("quality", "run") not in calls:
            raise ValueError("not materialized")
        return {"AAPL": {"event_id": "event", "quality_run_id": "run"}}

    monkeypatch.setattr(p3_collect_eod, "approved_gold", gold)
    monkeypatch.setattr(p3_collect_eod, "publish_latest",
                        lambda symbols: (calls.append(("publish", session)) or ("run", 1)))
    monkeypatch.setattr(p3_collect_eod, "wait_for_quality",
                        lambda run_id, count: calls.append(("quality", run_id)))
    monkeypatch.setattr(p3_collect_eod, "capture_session",
                        lambda day, directory: (calls.append(("capture", day)) or
                                                {"symbols": 1, "path": str(directory / "x")}))
    result = p3_collect_eod.collect_once(tmp_path)
    assert result["status"] == "captured"
    assert calls.index(("publish", session)) < calls.index(("quality", "run"))
    assert calls.index(("quality", "run")) < calls.index(("capture", session))
