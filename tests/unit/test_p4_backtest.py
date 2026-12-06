"""Research replay enforces next-open fills, costs and deterministic lineage."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from stock_pipeline.p4.backtest import BacktestConfig, run_research_backtest
from stock_pipeline.p4.contracts import Decision, GoldBar, SignalState
from stock_pipeline.p4.research_evaluation import run_approved_cost_sensitivity
from stock_pipeline.p4.research_evaluation import evaluate_research_replay, summarize_equity


UTC = timezone.utc


def _bars():
    dates = [date(2026, 12, day) for day in (1, 2, 3)]
    opens = [100, 110, 120]
    return [GoldBar(
        ticker="AAA", session=session,
        open_at=datetime(2026, 12, session.day, 14, 30, tzinfo=UTC),
        available_at=datetime(2026, 12, session.day, 14, 30, tzinfo=UTC)
        + timedelta(hours=15, minutes=43),
        open=price, close=price + 1, volume=1000,
        event_id=f"event-{session.day}", quality_run_id=f"quality-{session.day}",
        action_clean=True,
    ) for session, price in zip(dates, opens)]


def _decision(bars, index, state):
    bar, future = bars[index:index + 2]
    return Decision(
        ticker="AAA", as_of_session=bar.session, target_session=future.session,
        signal_time=bar.available_at + timedelta(minutes=3),
        data_cutoff=bar.available_at + timedelta(minutes=1),
        state=state, reason_code="fixture-rule", rule_version="rule-v1",
        model_version="fixture-model", feature_version="p3-price-only-features-v1",
        dataset_fingerprint_sha256="a" * 64,
        code_sha="b" * 40,
        gold_event_id=bar.event_id, quality_run_id=bar.quality_run_id,
        predicted_return=0.02 if state == SignalState.BUY else -0.02,
        uncertainty=None, uncertainty_validated=False, confidence=None,
        eligible_fill_session=(future.session if state in {
            SignalState.BUY, SignalState.SELL,
        } else None),
    )


def _config(**changes):
    values = dict(initial_cash=Decimal("1000"), order_notional=Decimal("500"),
                  commission_bps=Decimal("10"), slippage_bps=Decimal("10"),
                  max_volume_fraction=Decimal("1"),
                  max_position_fraction=Decimal("1"), lot_size=1)
    values.update(changes)
    return BacktestConfig(**values)


def test_next_session_fills_pay_costs_and_replay_is_deterministic():
    bars = _bars()
    decisions = [_decision(bars, 0, SignalState.BUY),
                 _decision(bars, 1, SignalState.SELL)]
    report = run_research_backtest(bars=bars, decisions=decisions, config=_config())
    assert report == run_research_backtest(bars=bars, decisions=decisions,
                                           config=_config())
    assert report["run_id"].startswith("p4-research-")
    assert [event["fill_session"] for event in report["events"]] == [
        "2026-12-02", "2026-12-03",
    ]
    assert [event["quantity"] for event in report["events"]] == ["4", "4"]
    assert Decimal(report["events"][0]["execution_price"]) == Decimal("110.110")
    assert Decimal(report["events"][1]["execution_price"]) == Decimal("119.880")
    assert Decimal(report["final_cash"]) == Decimal("1038.16004")
    assert report["final_shares"] == "0"
    assert report["research_only"] is True
    assert report["performance_claim_eligible"] is False
    assert report["cost_assumptions_approved"] is False


def test_equity_metrics_include_intraperiod_drawdown():
    metrics = summarize_equity([Decimal(x) for x in ("100", "120", "90", "110")])
    assert metrics["max_drawdown"] == pytest.approx(-0.25)
    assert metrics["total_return"] == pytest.approx(0.1)
    assert metrics["daily_return_observations"] == 3


def test_strategy_report_keeps_costs_and_reproducible_benchmark_uncertainty():
    bars = _bars()
    decisions = [_decision(bars, 0, SignalState.BUY), _decision(bars, 1, SignalState.SELL)]
    args = dict(bars=bars, decisions=decisions, config=_config(), bootstrap_samples=100)
    report = evaluate_research_replay(**args)
    assert report == evaluate_research_replay(**args)
    assert report["strategy"]["total_return"] == pytest.approx(0.03816004)
    assert report["fills"] == 2
    assert report["benchmarks"]["cash_zero_return"]["total_return"] == 0
    assert report["benchmarks"]["frictionless_buy_and_hold_price_reference"]["total_return"] == pytest.approx(0.1)
    assert report["paired_block_bootstrap"]["sessions"] == len(bars)
    assert report["paired_block_bootstrap"]["status"] == "insufficient_sessions"
    assert report["paired_block_bootstrap"]["mean_daily_log_excess_ci_95"] is None
    assert report["benchmark_approved"] is False
    assert report["performance_claim_eligible"] is False


def test_bootstrap_reports_interval_on_a_longer_marked_curve():
    import exchange_calendars as xcals

    template = _bars()[0]
    sessions = xcals.get_calendar("XNYS").sessions_window("2026-12-01", 15)
    bars = []
    for index, session in enumerate(sessions):
        shift = session.date() - template.session
        bars.append(replace(
            template, session=session.date(), open_at=template.open_at + shift,
            available_at=template.available_at + shift, event_id=f"long-{index}",
            open=100 + index, close=101 + index,
        ))
    report = evaluate_research_replay(
        bars=bars, decisions=[_decision(bars, 0, SignalState.BUY)],
        config=_config(), bootstrap_samples=100,
    )
    interval = report["paired_block_bootstrap"]
    assert interval["status"] == "computed"
    assert interval["samples"] == 100
    low, high = interval["mean_daily_log_excess_ci_95"]
    assert low <= high


def test_hold_and_no_signal_never_create_fills():
    bars = _bars()
    hold = _decision(bars, 0, SignalState.HOLD)
    no_signal = replace(
        _decision(bars, 1, SignalState.NO_SIGNAL), data_cutoff=None,
        model_version=None, feature_version=None,
        dataset_fingerprint_sha256=None, code_sha=None, predicted_return=None,
    )
    report = run_research_backtest(
        bars=bars, decisions=[hold, no_signal], config=_config(),
    )
    assert all(event["fill_session"] is None for event in report["events"])
    assert report["final_cash"] == "1000"


def test_backtest_refuses_lookahead_late_gold_and_unverified_actions():
    bars = _bars()
    decision = _decision(bars, 0, SignalState.BUY)
    with pytest.raises(ValueError, match="unavailable or mismatched"):
        run_research_backtest(
            bars=bars, decisions=[replace(decision, signal_time=bars[1].open_at)],
            config=_config(),
        )
    with pytest.raises(ValueError, match="future fill"):
        replace(decision, eligible_fill_session=bars[2].session)
    with pytest.raises(ValueError, match="unavailable or mismatched"):
        run_research_backtest(
            bars=bars, decisions=[replace(decision, target_session=bars[2].session,
                                          eligible_fill_session=bars[2].session)],
            config=_config(),
        )
    late = bars.copy()
    late[0] = replace(late[0], available_at=bars[1].open_at + timedelta(seconds=1))
    with pytest.raises(ValueError, match="before the next session open"):
        run_research_backtest(bars=late, decisions=[decision], config=_config())
    action = bars.copy()
    action[1] = replace(action[1], action_clean=False)
    with pytest.raises(ValueError, match="action-clean"):
        run_research_backtest(bars=action, decisions=[decision], config=_config())


def test_explicit_liquidity_and_position_limits_block_orders():
    bars = _bars()
    decision = _decision(bars, 0, SignalState.BUY)
    report = run_research_backtest(
        bars=bars, decisions=[decision],
        config=_config(max_volume_fraction=Decimal("0.0001")),
    )
    assert report["events"][0]["quantity"] == "0"
    assert report["events"][0]["reason_code"] == "order_blocked_by_cash_position_or_liquidity"
    with pytest.raises(ValueError, match="bounded costs/limits"):
        _config(commission_bps=-1)
    with pytest.raises(ValueError, match="bounded costs/limits"):
        _config(lot_size=1.5)


def test_liquidity_cap_uses_known_previous_volume_not_fill_day_volume():
    bars = _bars()
    bars[0] = replace(bars[0], volume=1)
    bars[1] = replace(bars[1], volume=1_000_000)
    report = run_research_backtest(
        bars=bars, decisions=[_decision(bars, 0, SignalState.BUY)],
        config=_config(max_volume_fraction=Decimal("0.5")),
    )
    assert report["events"][0]["quantity"] == "0"


def test_owner_cost_sensitivity_is_deterministic_and_research_only():
    bars = _bars()
    decisions = [_decision(bars, 0, SignalState.BUY),
                 _decision(bars, 1, SignalState.SELL)]
    report = run_approved_cost_sensitivity(bars=bars, decisions=decisions)
    assert report == run_approved_cost_sensitivity(bars=bars, decisions=decisions)
    assert report["policy_decision_id"] == "P4-OWNER-2026-12-05-01"
    assert report["performance_claim_eligible"] is False
    assert [item["cost_multiplier"] for item in report["scenarios"]] == [
        "0.5", "1", "2",
    ]
    assert [item["commission_bps"] for item in report["scenarios"]] == [
        "5.0", "10", "20",
    ]
