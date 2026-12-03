"""Point-in-time RSI and MACD from a clean, single-symbol Gold window."""

from __future__ import annotations

from datetime import date, datetime

from stock_pipeline.p4.contracts import GoldBar, IndicatorSnapshot, _aware


# EMA(26) needs 26 closes; its signal EMA(9) then needs eight more MACD values.
MIN_CLEAN_BARS = 34


def _ema(values: list[float], window: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    seed = sum(values[:window]) / window
    result[window - 1] = seed
    alpha = 2 / (window + 1)
    for index in range(window, len(values)):
        seed = alpha * values[index] + (1 - alpha) * seed
        result[index] = seed
    return result


def _rsi_14(closes: list[float]) -> float:
    changes = [new - old for old, new in zip(closes, closes[1:])]
    gain = sum(max(change, 0) for change in changes[:14]) / 14
    loss = sum(max(-change, 0) for change in changes[:14]) / 14
    for change in changes[14:]:
        gain = (13 * gain + max(change, 0)) / 14
        loss = (13 * loss + max(-change, 0)) / 14
    if loss == 0:
        return 100.0 if gain > 0 else 50.0
    return 100 - 100 / (1 + gain / loss)


def compute_indicators(
    bars: list[GoldBar], *, as_of_session: date, data_cutoff: datetime,
) -> IndicatorSnapshot:
    """Use only the latest 34 action-clean Gold bars available by cutoff."""
    _aware(data_cutoff, "data_cutoff")
    if len(bars) < MIN_CLEAN_BARS or bars[-1].session != as_of_session:
        raise ValueError("RSI/MACD needs 34 bars ending at the as-of session")
    window = bars[-MIN_CLEAN_BARS:]
    if len({bar.ticker for bar in window}) != 1 or len({bar.session for bar in window}) != len(window) or (
        [bar.session for bar in window] != sorted(bar.session for bar in window)
    ):
        raise ValueError("Indicator window must contain one ordered symbol")
    if any(bar.available_at > data_cutoff for bar in window):
        raise ValueError("Indicator window includes Gold unavailable at cutoff")
    if any(not bar.action_clean for bar in window):
        raise ValueError("Indicator window has an unresolved corporate action")
    closes = [bar.close for bar in window]
    fast = _ema(closes, 12)
    slow = _ema(closes, 26)
    macd_values = [fast[index] - slow[index] for index in range(25, len(closes))]
    signal = _ema(macd_values, 9)[-1]
    histogram = macd_values[-1] - signal
    return IndicatorSnapshot(
        ticker=window[-1].ticker, as_of_session=as_of_session,
        gold_event_id=window[-1].event_id,
        rsi_14=_rsi_14(closes), macd_histogram=histogram,
    )
