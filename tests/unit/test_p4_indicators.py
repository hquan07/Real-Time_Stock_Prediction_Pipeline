"""Indicators use only the as-of, action-clean Gold window."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from stock_pipeline.p4.contracts import GoldBar
from stock_pipeline.p4.indicators import compute_indicators


UTC = timezone.utc


def _bars(closes):
    start = date(2026, 1, 1)
    return [GoldBar(
        ticker="AAA", session=start + timedelta(days=index),
        open_at=datetime(2026, 1, 1, 14, 30, tzinfo=UTC) + timedelta(days=index),
        available_at=datetime(2026, 1, 1, 21, tzinfo=UTC) + timedelta(days=index),
        open=close, close=close, volume=1000,
        event_id=f"event-{index}", quality_run_id=f"run-{index}",
        action_clean=True,
    ) for index, close in enumerate(closes)]


def test_rsi_macd_reflect_trend_without_future_bars():
    rising = _bars([100 * 1.02 ** index for index in range(34)])
    result = compute_indicators(
        rising, as_of_session=rising[-1].session,
        data_cutoff=rising[-1].available_at,
    )
    assert result.rsi_14 == pytest.approx(100)
    assert result.macd_histogram > 0
    assert result.gold_event_id == rising[-1].event_id
    falling = _bars([200 - 0.45 * index ** 1.5 for index in range(34)])
    result = compute_indicators(
        falling, as_of_session=falling[-1].session,
        data_cutoff=falling[-1].available_at,
    )
    assert result.rsi_14 == pytest.approx(0)
    assert result.macd_histogram < 0
    flat = _bars([100] * 34)
    result = compute_indicators(flat, as_of_session=flat[-1].session,
                                data_cutoff=flat[-1].available_at)
    assert result.rsi_14 == 50
    assert result.macd_histogram == pytest.approx(0)


def test_indicator_window_rejects_missing_late_or_action_bars():
    bars = _bars([100 + index for index in range(34)])
    with pytest.raises(ValueError, match="34 bars"):
        compute_indicators(bars[:-1], as_of_session=bars[-2].session,
                           data_cutoff=bars[-2].available_at)
    with pytest.raises(ValueError, match="unavailable"):
        compute_indicators(bars, as_of_session=bars[-1].session,
                           data_cutoff=bars[-1].available_at - timedelta(seconds=1))
    changed = bars.copy()
    changed[20] = replace(changed[20], action_clean=False)
    with pytest.raises(ValueError, match="corporate action"):
        compute_indicators(changed, as_of_session=bars[-1].session,
                           data_cutoff=bars[-1].available_at)
    changed = bars.copy()
    changed[-1] = replace(changed[-1], ticker="BBB")
    with pytest.raises(ValueError, match="one ordered symbol"):
        compute_indicators(changed, as_of_session=bars[-1].session,
                           data_cutoff=bars[-1].available_at)
