"""P4 decisions retain lineage and fail closed on unavailable inputs."""

from dataclasses import replace
from datetime import date, datetime, timezone

import pytest

from stock_pipeline.p4.contracts import (
    Decision, Forecast, IndicatorSnapshot, MarketContext, RuleConfig, SignalState,
)
from stock_pipeline.p4.signals import decide


UTC = timezone.utc


def _inputs(return_value=0.02, *, rsi=40, histogram=0.5):
    as_of = date(2026, 12, 1)
    target = date(2026, 12, 2)
    forecast = Forecast(
        ticker="AAA", as_of_session=as_of, target_session=target,
        created_at=datetime(2026, 12, 2, 6, 15, tzinfo=UTC),
        data_cutoff=datetime(2026, 12, 2, 6, 14, tzinfo=UTC),
        predicted_return=return_value, model_version="fixture-model-v1",
        feature_version="p3-price-only-features-v1",
        dataset_fingerprint_sha256="a" * 64, code_sha="b" * 40,
        gold_event_id="event-aaa-1", quality_run_id="quality-1",
    )
    context = MarketContext(
        ticker="AAA", as_of_session=as_of, gold_event_id="event-aaa-1",
        quality_run_id="quality-1",
        decision_at=datetime(2026, 12, 2, 6, 16, tzinfo=UTC),
        next_session=target,
        next_open_at=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        gold_available_at=datetime(2026, 12, 2, 6, 13, tzinfo=UTC),
        action_observed_at=datetime(2026, 12, 2, 6, 14, tzinfo=UTC),
        features_complete=True, action_window_clean=True,
        model_current=True, in_distribution=True, risk_allowed=True,
    )
    indicators = IndicatorSnapshot(
        ticker="AAA", as_of_session=as_of, gold_event_id="event-aaa-1",
        rsi_14=rsi, macd_histogram=histogram,
    )
    rule = RuleConfig(
        version="fixture-rule-v1", min_abs_return=0.01,
        buy_rsi_max=60, sell_rsi_min=40,
    )
    return forecast, context, indicators, rule


def test_research_rule_distinguishes_buy_sell_hold_and_no_signal():
    forecast, context, indicators, rule = _inputs()
    buy = decide(forecast=forecast, context=context, indicators=indicators, rule=rule)
    assert buy.state == SignalState.BUY
    assert buy.eligible_fill_session == context.next_session
    assert buy.gold_event_id == forecast.gold_event_id
    assert buy.model_version == forecast.model_version
    assert buy.confidence is None and buy.research_only is True

    sell = decide(
        forecast=replace(forecast, predicted_return=-0.02), context=context,
        indicators=replace(indicators, rsi_14=70, macd_histogram=-0.5), rule=rule,
    )
    assert sell.state == SignalState.SELL
    hold = decide(
        forecast=replace(forecast, predicted_return=0.005), context=context,
        indicators=indicators, rule=rule,
    )
    assert hold.state == SignalState.HOLD and hold.reason_code == "valid_no_trade_rule"
    assert hold.eligible_fill_session is None
    missing = decide(forecast=None, context=context, indicators=None, rule=rule)
    assert missing.state == SignalState.NO_SIGNAL
    assert missing.reason_code == "no_approved_forecast"
    assert missing.eligible_fill_session is None


@pytest.mark.parametrize("change,reason", [
    ({"gold_available_at": datetime(2026, 12, 2, 6, 15, tzinfo=UTC)},
     "gold_unavailable_at_cutoff"),
    ({"action_observed_at": None}, "action_window_unverified"),
    ({"action_window_clean": False}, "action_window_unverified"),
    ({"features_complete": False}, "features_missing_or_mismatched"),
    ({"model_current": False}, "model_stale"),
    ({"in_distribution": False}, "out_of_distribution"),
    ({"risk_allowed": False}, "risk_blocked"),
    ({"next_open_at": datetime(2026, 12, 2, 6, 15, tzinfo=UTC)},
     "next_open_not_future"),
])
def test_each_invalid_condition_returns_no_signal(change, reason):
    forecast, context, indicators, rule = _inputs()
    blocked = decide(
        forecast=forecast, context=replace(context, **change),
        indicators=indicators, rule=rule,
    )
    assert blocked.state == SignalState.NO_SIGNAL
    assert blocked.reason_code == reason


def test_lineage_and_time_mismatch_do_not_emit_directional_signal():
    forecast, context, indicators, rule = _inputs()
    assert decide(
        forecast=replace(forecast, gold_event_id="different"), context=context,
        indicators=indicators, rule=rule,
    ).reason_code == "forecast_gold_lineage_mismatch"
    assert decide(
        forecast=forecast, context=context,
        indicators=replace(indicators, gold_event_id="different"), rule=rule,
    ).reason_code == "features_missing_or_mismatched"
    assert decide(
        forecast=replace(forecast, created_at=datetime(2026, 12, 2, 6, 17, tzinfo=UTC)),
        context=context, indicators=indicators, rule=rule,
    ).reason_code == "forecast_after_decision_or_open"
    late_forecast = replace(
        forecast,
        data_cutoff=datetime(2026, 12, 2, 6, 17, tzinfo=UTC),
        created_at=datetime(2026, 12, 2, 6, 18, tzinfo=UTC),
    )
    blocked = decide(
        forecast=late_forecast, context=context, indicators=indicators, rule=rule,
    )
    assert blocked.state == SignalState.NO_SIGNAL
    assert blocked.reason_code == "forecast_after_decision_or_open"
    assert blocked.data_cutoff is None


def test_unvalidated_confidence_and_implicit_thresholds_are_rejected():
    forecast, context, indicators, rule = _inputs()
    decision = decide(forecast=forecast, context=context, indicators=indicators, rule=rule)
    with pytest.raises(ValueError, match="no approved confidence"):
        replace(decision, confidence=0.9)
    with pytest.raises(ValueError, match="Explicit research rule"):
        RuleConfig(version="hidden-default", min_abs_return=0, buy_rsi_max=60,
                   sell_rsi_min=40)
    with pytest.raises(ValueError, match="Validated uncertainty"):
        replace(forecast, uncertainty_validated=True)
