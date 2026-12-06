"""P3 dataset gate must detect sparse and duplicated Gold series."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from scripts import p3_export_yfinance
from scripts.p3_data_preflight import write_manifest
from stock_pipeline.ml.preflight import assess_gold_rows, research_sessions


SESSIONS = [date(2026, 11, 25), date(2026, 11, 27), date(2026, 11, 30)]
SNAPSHOT = datetime(2026, 11, 30, 23, tzinfo=timezone.utc)


def bar(symbol: str, session: date, suffix: str = "") -> dict:
    return {
        "symbol": symbol, "session": session,
        "event_id": f"{symbol}-{session}{suffix}",
        "event_time_utc": datetime.combine(session, datetime.min.time(), timezone.utc),
        "as_of_time": SNAPSHOT - timedelta(hours=2),
        "quality_finished_at": SNAPSHOT - timedelta(hours=3),
        "quality_run_id": "passed-run", "bar_version": 1,
        "open": 100.0, "high": 102.0, "low": 99.0,
        "close": 101.0, "volume": 1000,
    }


def test_xnys_window_excludes_holiday_and_weekend():
    assert research_sessions(date(2026, 11, 30), 3) == SESSIONS
    with pytest.raises(ValueError, match="not an XNYS"):
        research_sessions(date(2026, 11, 26), 3)


def test_complete_coverage_has_stable_fingerprint_and_sealed_holdout():
    rows = [bar(symbol, session) for symbol in ("AAPL", "MSFT") for session in SESSIONS]
    first = assess_gold_rows(rows, symbols=["AAPL", "MSFT"], sessions=SESSIONS,
                             snapshot_at=SNAPSHOT, holdout_sessions=1)
    second = assess_gold_rows(list(reversed(rows)), symbols=["AAPL", "MSFT"],
                              sessions=SESSIONS, snapshot_at=SNAPSHOT,
                              holdout_sessions=1)
    assert first["data_ready"] and first["freeze_ready"]
    assert first["promotion_ready"] is False
    assert first["holdout_first_session"] == "2026-11-30"
    assert first["fingerprint_sha256"] == second["fingerprint_sha256"]


def test_missing_duplicate_and_invalid_availability_fail_gate():
    rows = [bar("AAPL", session) for session in SESSIONS]
    rows += [bar("MSFT", SESSIONS[0]), bar("MSFT", SESSIONS[0], "-duplicate")]
    rows[0]["as_of_time"] = SNAPSHOT - timedelta(hours=4)
    report = assess_gold_rows(rows, symbols=["AAPL", "MSFT"], sessions=SESSIONS,
                              snapshot_at=SNAPSHOT, holdout_sessions=1)
    assert not report["data_ready"]
    assert report["coverage"]["MSFT"]["missing_sessions"] == 2
    assert report["coverage"]["MSFT"]["duplicate_sessions"] == 1
    assert report["invalid_availability_rows"] == 1


def test_future_row_is_rejected_instead_of_entering_snapshot():
    future = bar("AAPL", SESSIONS[0])
    future["as_of_time"] = SNAPSHOT + timedelta(seconds=1)
    with pytest.raises(ValueError, match="after the snapshot cutoff"):
        assess_gold_rows([future], symbols=["AAPL"], sessions=SESSIONS,
                         snapshot_at=SNAPSHOT, holdout_sessions=1)


def test_historical_export_validates_exact_sessions_and_is_immutable(monkeypatch, tmp_path):
    calls = []

    class Ticker:
        def history(self, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame(
                {"Open": [100.0, 101.0], "High": [102.0, 103.0],
                 "Low": [99.0, 100.0], "Close": [101.0, 102.0],
                 "Volume": [1000, 1100]},
                index=pd.DatetimeIndex(["2026-11-25", "2026-11-27"],
                                      tz="America/New_York"),
            )

    monkeypatch.setattr(p3_export_yfinance.yf, "Ticker", lambda _symbol: Ticker())
    rows = p3_export_yfinance.fetch_rows(
        ["AAPL"], SESSIONS[:2], now=SNAPSHOT,
    )
    assert len(rows) == 2
    assert calls[0]["start"] == "2026-11-25"
    assert calls[0]["end"] == "2026-11-28"
    assert rows[0]["event_time_utc"].endswith("+00:00")
    path = tmp_path / "research.csv"
    p3_export_yfinance.write_export(path, rows, metadata={"source": "yfinance"})
    assert path.exists() and path.with_suffix(".csv.metadata.json").exists()
    with pytest.raises(FileExistsError):
        p3_export_yfinance.write_export(path, rows, metadata={"source": "yfinance"})

    with pytest.raises(ValueError, match="Missing 1"):
        p3_export_yfinance.fetch_rows(["AAPL"], SESSIONS,
                                      now=SNAPSHOT)


def test_frozen_manifest_cannot_be_overwritten(tmp_path):
    path = tmp_path / "manifest.json"
    write_manifest(path, {"data_ready": True}, [bar("AAPL", SESSIONS[0])])
    contents = path.read_text()
    assert '"policy": "p3-price-only-retrospective-v1"' in contents
    with pytest.raises(FileExistsError):
        write_manifest(path, {"data_ready": True}, [bar("MSFT", SESSIONS[1])])
    assert path.read_text() == contents
