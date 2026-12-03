"""P4 read-only bridge rejects calendar, availability and lineage gaps."""

from datetime import date, datetime, timedelta, timezone
import json

import exchange_calendars as xcals
import pandas as pd
import pytest

from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, load_owner_policy
from stock_pipeline.ml.research_dataset import FEATURE_CONTRACT_VERSION
from stock_pipeline.p4.indicators import compute_indicators
from stock_pipeline.p4.research_adapter import (
    adapt_p3_forecast, load_research_forecast, load_research_window,
    load_universe_windows,
    prepare_research_window,
)


UTC = timezone.utc


def _fixture(tmp_path, *, as_of=date(2026, 12, 2)):
    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(
        pd.Timestamp(as_of) - pd.Timedelta(days=110), pd.Timestamp(as_of),
    )[-34:]
    rows = []
    policy_version = load_owner_policy()["version"]
    for index, session in enumerate(sessions):
        day = session.date()
        available = calendar.session_close(session).to_pydatetime() + timedelta(minutes=2)
        observed = available + timedelta(minutes=1)
        row = {
            "ticker": "AAA", "date": pd.Timestamp(day, tz="UTC"),
            "open": 100 + index, "close": 101 + index,
            "volume": 1000, "as_of_time": available,
            "event_id": f"event-{day}", "quality_run_id": f"quality-{day}",
        }
        rows.append(row)
        payload = {
            "schema": ACTION_SCHEMA, "policy_version": policy_version,
            "session": day.isoformat(), "source": "yfinance",
            "source_library_version": "fixture", "observed_at": observed.isoformat(),
            "rows": [{
                "symbol": "AAA", "event_id": row["event_id"],
                "quality_run_id": row["quality_run_id"],
                "bar_match_verified": True, "dividend": 0, "split_ratio": 0,
            }],
        }
        (tmp_path / f"{day}.json").write_text(json.dumps(payload), encoding="utf-8")
    cutoff = rows[-1]["as_of_time"] + timedelta(minutes=5)
    return pd.DataFrame(rows), cutoff


def _prepare(frame, cutoff, directory):
    return prepare_research_window(
        frame, ticker="AAA", as_of_session=date(2026, 12, 2),
        availability_cutoff=cutoff, action_directory=directory,
    )


def _forecast(window):
    latest = window.bars[-1]
    return {
        "status": "success", "predictions_saved": 0,
        "model_version": "fixture-approved-model",
        "predictions": [{
            "ticker": "AAA", "as_of_session": latest.session.isoformat(),
            "availability_cutoff": window.availability_cutoff.isoformat(),
            "gold_event_id": latest.event_id,
            "quality_run_id": latest.quality_run_id,
            "model_version": "fixture-approved-model",
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "dataset_fingerprint_sha256": "a" * 64,
            "code_sha": "b" * 40, "predicted_return": 0.02,
            "research_only": True,
        }],
    }


def test_full_xnys_window_and_p3_forecast_mapping(tmp_path):
    frame, cutoff = _fixture(tmp_path)
    window = _prepare(frame, cutoff, tmp_path)
    assert len(window.bars) == 34
    assert window.next_session == date(2026, 12, 3)
    assert window.next_open_at == datetime(2026, 12, 3, 14, 30, tzinfo=UTC)
    assert xcals.get_calendar("XNYS").session_close(
        pd.Timestamp("2026-11-27")
    ).to_pydatetime() == datetime(2026, 11, 27, 18, tzinfo=UTC)
    assert compute_indicators(
        list(window.bars), as_of_session=date(2026, 12, 2),
        data_cutoff=cutoff,
    ).gold_event_id == window.bars[-1].event_id
    forecast = adapt_p3_forecast(
        _forecast(window), window=window,
        returned_at=cutoff + timedelta(minutes=1),
    )
    assert forecast.target_session == window.next_session
    assert forecast.gold_event_id == window.bars[-1].event_id
    assert forecast.uncertainty is None


def test_market_calendar_rejects_holiday_gap_and_late_gold(tmp_path):
    frame, cutoff = _fixture(tmp_path)
    with pytest.raises(ValueError, match="not an XNYS"):
        prepare_research_window(
            frame, ticker="AAA", as_of_session=date(2026, 11, 26),
            availability_cutoff=cutoff, action_directory=tmp_path,
        )
    with pytest.raises(ValueError, match="missing, duplicated or out"):
        _prepare(frame.drop(index=10), cutoff, tmp_path)
    late = frame.copy()
    late.loc[10, "as_of_time"] = (
        xcals.get_calendar("XNYS").session_open(
            pd.Timestamp(frame.loc[11, "date"].date())
        ).to_pydatetime() + timedelta(seconds=1)
    )
    with pytest.raises(ValueError, match="Gold was not available"):
        _prepare(late, cutoff, tmp_path)


def test_action_snapshots_must_match_and_be_timely(tmp_path):
    frame, cutoff = _fixture(tmp_path)
    path = tmp_path / "2026-12-02.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["rows"][0]["event_id"] = "different"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="lineage mismatch"):
        _prepare(frame, cutoff, tmp_path)
    payload["rows"][0]["event_id"] = frame.iloc[-1]["event_id"]
    payload["rows"][0]["dividend"] = 0.5
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="crosses an action"):
        _prepare(frame, cutoff, tmp_path)
    payload["rows"][0]["dividend"] = 0
    payload["observed_at"] = (cutoff + timedelta(minutes=1)).isoformat()
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="not available before next open"):
        _prepare(frame, cutoff, tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="Missing action snapshot"):
        _prepare(frame, cutoff, tmp_path)


def test_forecast_adapter_rejects_save_mismatch_and_late_return(tmp_path):
    frame, cutoff = _fixture(tmp_path)
    window = _prepare(frame, cutoff, tmp_path)
    result = _forecast(window)
    with pytest.raises(ValueError, match="no-save"):
        adapt_p3_forecast(
            {**result, "predictions_saved": 1}, window=window,
            returned_at=cutoff + timedelta(minutes=1),
        )
    result["predictions"][0]["gold_event_id"] = "different"
    with pytest.raises(ValueError, match="does not match"):
        adapt_p3_forecast(
            result, window=window, returned_at=cutoff + timedelta(minutes=1),
        )
    result = _forecast(window)
    with pytest.raises(ValueError, match="does not match"):
        adapt_p3_forecast(result, window=window, returned_at=window.next_open_at)


def test_loader_uses_p3_read_only_gold_reader(monkeypatch, tmp_path):
    frame, cutoff = _fixture(tmp_path)
    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return frame

    monkeypatch.setattr(
        "stock_pipeline.p4.research_adapter.load_gold_history", fake_load,
    )
    window = load_research_window(
        ticker="AAA", as_of_session=date(2026, 12, 2),
        availability_cutoff=cutoff, action_directory=tmp_path,
    )
    assert window.bars[-1].ticker == "AAA"
    assert calls[0]["symbols"] == ["AAA"]
    assert calls[0]["availability_cutoff"] == cutoff


def test_forecast_loader_calls_p3_only_in_no_save_mode(tmp_path):
    frame, cutoff = _fixture(tmp_path)
    window = _prepare(frame, cutoff, tmp_path)
    calls = []

    def fake_inference(**kwargs):
        calls.append(kwargs)
        return _forecast(window)

    forecast = load_research_forecast(
        window=window, clock=lambda: cutoff + timedelta(minutes=1),
        inference=fake_inference,
    )
    assert forecast.gold_event_id == window.bars[-1].event_id
    assert calls[0]["save_predictions"] is False
    assert calls[0]["tickers"] == ["AAA"]
    assert calls[0]["availability_cutoff"] == cutoff
    with pytest.raises(ValueError, match="no-save result"):
        load_research_forecast(
            window=window, clock=lambda: cutoff + timedelta(minutes=1),
            inference=lambda **kwargs: {"status": "failed", "predictions_saved": 0},
        )


def test_named_universe_requires_every_gold_and_action_row(monkeypatch, tmp_path):
    frame, cutoff = _fixture(tmp_path)
    other = frame.copy()
    other["ticker"] = "BBB"
    other["event_id"] = other["event_id"].map(lambda value: value + "-bbb")
    other["quality_run_id"] = other["quality_run_id"].map(
        lambda value: value + "-bbb"
    )
    combined = pd.concat([frame, other], ignore_index=True)
    monkeypatch.setattr(
        "stock_pipeline.p4.research_adapter.load_gold_history",
        lambda **kwargs: combined,
    )
    with pytest.raises(ValueError, match="universe mismatch"):
        load_universe_windows(
            symbols=["AAA", "BBB"], as_of_session=date(2026, 12, 2),
            availability_cutoff=cutoff, action_directory=tmp_path,
        )
    for _, row in other.iterrows():
        path = tmp_path / f"{row['date'].date()}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["rows"].append({
            "symbol": "BBB", "event_id": row["event_id"],
            "quality_run_id": row["quality_run_id"],
            "bar_match_verified": True, "dividend": 0, "split_ratio": 0,
        })
        path.write_text(json.dumps(payload), encoding="utf-8")
    windows = load_universe_windows(
        symbols=["AAA", "BBB"], as_of_session=date(2026, 12, 2),
        availability_cutoff=cutoff, action_directory=tmp_path,
    )
    assert set(windows) == {"AAA", "BBB"}
    assert all(len(window.bars) == 34 for window in windows.values())
    monkeypatch.setattr(
        "stock_pipeline.p4.research_adapter.load_gold_history",
        lambda **kwargs: frame,
    )
    with pytest.raises(ValueError, match="universe is incomplete"):
        load_universe_windows(
            symbols=["AAA", "BBB"], as_of_session=date(2026, 12, 2),
            availability_cutoff=cutoff, action_directory=tmp_path,
        )
