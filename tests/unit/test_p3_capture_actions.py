"""P3 action capture preserves source flags and immutable snapshots."""

from datetime import date
import json

import pandas as pd
import pytest

from scripts.p3_capture_actions import provider_action, write_once


@pytest.mark.parametrize("omit_actions", [False, True])
def test_provider_action_uses_explicit_raw_action_aware_daily_bar(monkeypatch, omit_actions):
    calls = []

    class FakeTicker:
        def __init__(self, symbol):
            assert symbol == "AAA"

        def history(self, **kwargs):
            calls.append(kwargs)
            bar = pd.DataFrame(
                {"Dividends": [0.5], "Stock Splits": [0.0],
                 "Open": [100.0], "High": [102.0], "Low": [99.0],
                 "Close": [101.0], "Volume": [1000]},
                index=pd.DatetimeIndex(["2026-12-01"], tz="America/New_York"),
            )
            return bar.drop(columns="Stock Splits") if omit_actions else bar

    monkeypatch.setattr("scripts.p3_capture_actions.yf.Ticker", FakeTicker)
    if omit_actions:
        with pytest.raises(ValueError, match="action fields are missing"):
            provider_action("AAA", date(2026, 12, 1))
        return
    result = provider_action("AAA", date(2026, 12, 1))
    assert result["dividend"] == 0.5
    assert result["split_ratio"] == 0
    assert result["close"] == 101.0
    assert calls[0]["auto_adjust"] is False
    assert calls[0]["actions"] is True
    assert calls[0]["interval"] == "1d"


def test_action_snapshot_write_is_create_only(tmp_path):
    path = tmp_path / "2026-12-01.json"
    write_once(path, {"session": "2026-12-01", "rows": []})
    assert json.loads(path.read_text())["session"] == "2026-12-01"
    with pytest.raises(FileExistsError):
        write_once(path, {"session": "2026-12-01", "rows": ["changed"]})
    assert json.loads(path.read_text())["rows"] == []
