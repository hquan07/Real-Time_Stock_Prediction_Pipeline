"""Paper rehearsal uses the decision rule and leaves blocked trades unfilled."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from stock_pipeline.p4.backtest import BacktestConfig, run_research_backtest
from stock_pipeline.p4.contracts import (
    Forecast, GoldBar, IndicatorSnapshot, MarketContext, RuleConfig, SignalState,
)
from stock_pipeline.p4.paper_rehearsal import (
    evaluate_paper_rehearsal, record_paper_rehearsal,
)
from stock_pipeline.p4.paper_risk import PaperRiskPolicy, PaperRiskSnapshot


UTC = timezone.utc
AS_OF = date(2026, 12, 2)
NEXT = date(2026, 12, 3)
DECISION_AT = datetime(2026, 12, 3, 6, 20, tzinfo=UTC)


def _inputs():
    bar = GoldBar(
        ticker="AAA", session=AS_OF,
        open_at=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        available_at=DECISION_AT - timedelta(minutes=3),
        open=100, close=101, volume=1000,
        event_id="event-1", quality_run_id="quality-1", action_clean=True,
    )
    next_bar = GoldBar(
        ticker="AAA", session=NEXT,
        open_at=datetime(2026, 12, 3, 14, 30, tzinfo=UTC),
        available_at=datetime(2026, 12, 3, 21, tzinfo=UTC),
        open=102, close=103, volume=1000,
        event_id="event-2", quality_run_id="quality-2", action_clean=True,
    )
    forecast = Forecast(
        ticker="AAA", as_of_session=AS_OF, target_session=NEXT,
        created_at=DECISION_AT - timedelta(minutes=1),
        data_cutoff=DECISION_AT - timedelta(minutes=2),
        predicted_return=0.02, model_version="fixture-model",
        feature_version="p3-price-only-features-v1",
        dataset_fingerprint_sha256="a" * 64, code_sha="b" * 40,
        gold_event_id=bar.event_id, quality_run_id=bar.quality_run_id,
    )
    context = MarketContext(
        ticker="AAA", as_of_session=AS_OF, gold_event_id=bar.event_id,
        quality_run_id=bar.quality_run_id, decision_at=DECISION_AT,
        next_session=NEXT, next_open_at=next_bar.open_at,
        gold_available_at=bar.available_at,
        action_observed_at=DECISION_AT - timedelta(minutes=2),
        features_complete=True, action_window_clean=True,
        model_current=True, in_distribution=True, risk_allowed=True,
    )
    indicators = IndicatorSnapshot(
        ticker="AAA", as_of_session=AS_OF, gold_event_id=bar.event_id,
        rsi_14=40, macd_histogram=0.5,
    )
    rule = RuleConfig(
        version="fixture-rule", min_abs_return=0.01,
        buy_rsi_max=60, sell_rsi_min=40,
    )
    policy = PaperRiskPolicy(
        version="fixture-risk", max_order_notional=Decimal("100"),
        max_symbol_fraction=Decimal("0.2"),
        max_sector_fraction=Decimal("0.4"),
        max_gross_fraction=Decimal("0.6"),
        max_daily_loss_fraction=Decimal("0.05"),
        max_gold_age=timedelta(minutes=20), max_model_age=timedelta(days=30),
        manual_approval_required=True,
    )
    snapshot = PaperRiskSnapshot(
        ticker="AAA", observed_at=DECISION_AT,
        gold_available_at=bar.available_at,
        model_approved_at=DECISION_AT - timedelta(days=1),
        approval_id="fixture-approval",
        approval_at=DECISION_AT - timedelta(minutes=1),
        kill_switch=False, equity=Decimal("1000"),
        day_start_equity=Decimal("1000"), cash=Decimal("1000"),
        symbol_notional=0, sector_notional=0, gross_notional=0,
    )
    return [bar, next_bar], forecast, context, indicators, rule, snapshot, policy


def test_rehearsal_risk_block_is_the_decision_replayed_by_backtest():
    bars, forecast, context, indicators, rule, snapshot, policy = _inputs()
    arguments = dict(
        forecast=forecast, indicators=indicators, context=context,
        rule=rule, policy=policy, proposed_notional=Decimal("100"),
    )
    allowed = evaluate_paper_rehearsal(snapshot=snapshot, **arguments)
    assert allowed.decision.state == SignalState.BUY
    blocked = evaluate_paper_rehearsal(
        snapshot=replace(snapshot, kill_switch=True), **arguments,
    )
    assert blocked.decision.state == SignalState.NO_SIGNAL
    assert blocked.risk.reason_code == "kill_switch"
    config = BacktestConfig(
        initial_cash=Decimal("1000"), order_notional=Decimal("100"),
        commission_bps=Decimal("10"), slippage_bps=Decimal("10"),
        max_volume_fraction=Decimal("0.1"),
        max_position_fraction=Decimal("0.5"), lot_size=1,
    )
    report = run_research_backtest(
        bars=bars, decisions=[blocked.decision], config=config,
    )
    assert report["events"][0]["fill_session"] is None
    assert report["final_cash"] == "1000"


def test_rehearsal_record_serializes_decision_and_risk(monkeypatch):
    _, forecast, context, indicators, rule, snapshot, policy = _inputs()
    evaluation = evaluate_paper_rehearsal(
        forecast=forecast, indicators=indicators, context=context,
        rule=rule, snapshot=snapshot, policy=policy,
        proposed_notional=Decimal("100"),
    )
    recorded = []

    def fake_append(**kwargs):
        recorded.append(kwargs)
        return {"status": "created", "event_hash": "a" * 64}

    monkeypatch.setattr(
        "stock_pipeline.p4.paper_rehearsal.append_rehearsal_event", fake_append,
    )
    record_paper_rehearsal(
        run_id="p4-rehearsal-" + "a" * 24, first_sequence=0,
        evaluation=evaluation,
    )
    assert [item["event_type"] for item in recorded] == ["decision", "risk"]
    assert [item["sequence"] for item in recorded] == [0, 1]
    assert recorded[0]["payload"]["state"] == "BUY"
    assert recorded[0]["payload"]["research_only"] is True
    assert recorded[1]["payload"]["proposed_notional"] == "100"
    assert recorded[1]["payload"]["research_only"] is True
