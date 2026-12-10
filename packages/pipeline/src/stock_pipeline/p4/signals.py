"""Pure, research-only EOD decision function with fail-closed guards."""

from __future__ import annotations

from stock_pipeline.p4.contracts import (
    Decision, Forecast, IndicatorSnapshot, MarketContext, RuleConfig, SignalState,
)


def decide(
    *, forecast: Forecast | None, indicators: IndicatorSnapshot | None,
    context: MarketContext, rule: RuleConfig,
) -> Decision:
    """Evaluate a fixture or approved forecast without storing or publishing it."""
    def result(state: SignalState, reason: str) -> Decision:
        return Decision(
            ticker=context.ticker, as_of_session=context.as_of_session,
            target_session=context.next_session,
            signal_time=context.decision_at,
            data_cutoff=(
                forecast.data_cutoff if forecast and
                forecast.data_cutoff <= context.decision_at else None
            ),
            state=state, reason_code=reason, rule_version=rule.version,
            model_version=forecast.model_version if forecast else None,
            feature_version=forecast.feature_version if forecast else None,
            dataset_fingerprint_sha256=(
                forecast.dataset_fingerprint_sha256 if forecast else None
            ),
            code_sha=forecast.code_sha if forecast else None,
            gold_event_id=context.gold_event_id,
            quality_run_id=context.quality_run_id,
            predicted_return=forecast.predicted_return if forecast else None,
            uncertainty=forecast.uncertainty if forecast else None,
            uncertainty_validated=(forecast.uncertainty_validated if forecast else False),
            confidence=None,
            eligible_fill_session=(context.next_session if state in {
                SignalState.BUY, SignalState.SELL,
            } else None),
        )

    if context.next_open_at <= context.decision_at:
        return result(SignalState.NO_SIGNAL, "next_open_not_future")
    if forecast is None:
        return result(SignalState.NO_SIGNAL, "no_approved_forecast")
    if (forecast.ticker, forecast.as_of_session, forecast.target_session,
        forecast.gold_event_id, forecast.quality_run_id) != (
        context.ticker, context.as_of_session, context.next_session,
        context.gold_event_id, context.quality_run_id,
    ):
        return result(SignalState.NO_SIGNAL, "forecast_gold_lineage_mismatch")
    if forecast.created_at > context.decision_at or (
        forecast.created_at >= context.next_open_at
    ) or forecast.data_cutoff > context.decision_at:
        return result(SignalState.NO_SIGNAL, "forecast_after_decision_or_open")
    if context.gold_available_at > forecast.data_cutoff or (
        context.gold_available_at > context.decision_at
    ):
        return result(SignalState.NO_SIGNAL, "gold_unavailable_at_cutoff")
    if context.action_observed_at is None or (
        context.action_observed_at < context.gold_available_at
    ) or (
        context.action_observed_at > forecast.data_cutoff
    ) or not context.action_window_clean:
        return result(SignalState.NO_SIGNAL, "action_window_unverified")
    if not context.features_complete or indicators is None or (
        indicators.ticker, indicators.as_of_session, indicators.gold_event_id
    ) != (context.ticker, context.as_of_session, context.gold_event_id):
        return result(SignalState.NO_SIGNAL, "features_missing_or_mismatched")
    if not context.model_current:
        return result(SignalState.NO_SIGNAL, "model_stale")
    if not context.in_distribution:
        return result(SignalState.NO_SIGNAL, "out_of_distribution")
    if not context.risk_allowed:
        return result(SignalState.NO_SIGNAL, "risk_blocked")

    if forecast.predicted_return >= rule.min_abs_return and (
        indicators.rsi_14 <= rule.buy_rsi_max
    ) and indicators.macd_histogram > 0:
        return result(SignalState.BUY, "positive_forecast_confirmed")
    if forecast.predicted_return <= -rule.min_abs_return and (
        indicators.rsi_14 >= rule.sell_rsi_min
    ) and indicators.macd_histogram < 0:
        return result(SignalState.SELL, "negative_forecast_confirmed")
    return result(SignalState.HOLD, "valid_no_trade_rule")
