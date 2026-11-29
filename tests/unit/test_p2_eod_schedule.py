"""EOD orchestration must target the intended XNYS session on rerun."""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from stock_pipeline.ingestion.market_price import publish_yfinance
from stock_pipeline.orchestration.eod import (
    require_completed_session, session_from_interval_end,
)


def test_utc_schedule_maps_to_previous_ny_session_across_dst():
    assert session_from_interval_end(datetime(2026, 6, 9, 1, tzinfo=timezone.utc)) == date(2026, 6, 8)
    assert session_from_interval_end(datetime(2026, 11, 28, 1, tzinfo=timezone.utc)) == date(2026, 11, 27)


def test_holiday_and_unfinished_session_are_rejected():
    with pytest.raises(ValueError, match="not an XNYS"):
        require_completed_session(date(2026, 11, 26),
                                  now=datetime(2026, 11, 27, 1, tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="not a completed"):
        require_completed_session(date(2026, 11, 27),
                                  now=datetime(2026, 11, 27, 15, tzinfo=timezone.utc))


def test_explicit_session_fetch_uses_fixed_date_and_rejects_missing_bar(monkeypatch):
    calls = []

    class Ticker:
        def history(self, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame(
                {"Open": [100.0], "High": [105.0], "Low": [99.0],
                 "Close": [101.0], "Volume": [1000]},
                index=pd.DatetimeIndex(["2026-11-27"], tz="America/New_York"),
            )

    monkeypatch.setattr(publish_yfinance.yf, "Ticker", lambda _symbol: Ticker())
    now = datetime(2026, 11, 28, 1, tzinfo=timezone.utc)
    events = publish_yfinance.fetch_session_bars(["AAPL"], date(2026, 11, 27), now=now)
    assert len(events) == 1
    assert calls[0]["start"] == "2026-11-27"
    assert calls[0]["end"] == "2026-11-28"
    with pytest.raises(ValueError, match="exactly one"):
        publish_yfinance.fetch_session_bars(["AAPL"], date(2026, 11, 25), now=now)
