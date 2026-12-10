"""Gold reader binds availability and quality boundaries for P3 inference."""

from contextlib import contextmanager
from datetime import datetime, timezone
import sys
from types import SimpleNamespace

import pytest

from stock_pipeline.ml.gold_reader import load_gold_history


def test_gold_history_uses_passed_quality_and_explicit_cutoff(monkeypatch):
    calls = []
    row = (
        "AAPL", datetime(2026, 11, 27).date(), 100.0, 101.0, 99.0,
        100.5, 1000, datetime(2026, 11, 30, tzinfo=timezone.utc),
        "event-fixture", "quality-fixture",
    )

    class Result:
        def fetchall(self):
            return [row]

        def keys(self):
            return ["ticker", "session", "open", "high", "low", "close",
                    "volume", "as_of_time", "event_id", "quality_run_id"]

    class Session:
        def execute(self, query, params):
            calls.append((str(query), params))
            return Result()

    @contextmanager
    def fake_session():
        yield Session()

    monkeypatch.setitem(
        sys.modules, "stock_pipeline.db.db_connection",
        SimpleNamespace(get_session=fake_session),
    )
    cutoff = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
    frame = load_gold_history(
        as_of_session="2026-11-27", availability_cutoff=cutoff,
        symbols=["AAPL"],
    )
    assert len(frame) == 1
    assert frame.iloc[0]["event_id"] == "event-fixture"
    query, params = calls[0]
    assert "q.status = 'passed'" in query
    assert "g.source = 'yfinance' AND g.interval = '1d'" in query
    assert "g.as_of_time <= :availability_cutoff" in query
    assert "q.finished_at <= :availability_cutoff" in query
    assert params["availability_cutoff"] == cutoff
    assert params["symbols"] == ["AAPL"]


def test_gold_history_rejects_naive_cutoff():
    with pytest.raises(ValueError, match="timezone"):
        load_gold_history(
            as_of_session="2026-11-27", availability_cutoff=datetime(2026, 11, 30),
        )
