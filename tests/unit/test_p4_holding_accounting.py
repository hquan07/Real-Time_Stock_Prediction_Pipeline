"""Corporate-action accounting preserves entitlement and fails on missing evidence."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from stock_pipeline.p4.contracts import GoldBar
from stock_pipeline.p4.holding_accounting import HoldingAction, account_holding
from stock_pipeline.p4.research_evaluation import compare_holding_benchmark


UTC = timezone.utc
START = datetime(2026, 12, 1, 14, 30, tzinfo=UTC)


def _bars(prices):
    return [GoldBar(
        ticker="AAA", session=(START + timedelta(days=index)).date(),
        open_at=START + timedelta(days=index),
        available_at=START + timedelta(days=index, hours=10),
        open=price, close=price, volume=1000, event_id=f"bar-{index}",
        quality_run_id=f"quality-{index}", action_clean=False,
    ) for index, price in enumerate(prices)]


def _action(kind, amount, **changes):
    values = dict(event_id="action-1", ticker="AAA", kind=kind,
                  effective_at=START + timedelta(days=1),
                  observed_at=START + timedelta(days=1, hours=8),
                  source_reference="fixture-provider-record", amount=amount)
    values.update(changes)
    return HoldingAction(**values)


def _account(prices, actions, shares="10"):
    return account_holding(
        bars=_bars(prices), actions=actions, initial_shares=Decimal(shares),
        initial_cash=Decimal("0"), initial_at=START - timedelta(hours=1),
    )


def test_split_changes_quantity_and_preserves_equity_at_adjusted_price():
    report = _account([100, 50], [_action("split", Decimal("2"))])
    assert [Decimal(mark["equity"]) for mark in report["marks"]] == [1000, 1000]
    assert Decimal(report["marks"][-1]["shares"]) == 20
    assert report["performance_claim_eligible"] is False
    assert report["accounting_policy_approved"] is True
    assert report == _account([100, 50], [_action("split", Decimal("2"))])


def test_dividend_is_receivable_before_payment_and_cash_after_payment():
    action = _action("dividend", Decimal("1"), payment_at=START + timedelta(days=2, hours=2),
                     payment_observed_at=START + timedelta(days=2, hours=3),
                     payment_source_reference="fixture-paid-dividend")
    report = _account([100, 99, 99], [action])
    assert [Decimal(mark["equity"]) for mark in report["marks"]] == [1000, 1000, 1000]
    assert Decimal(report["marks"][1]["cash"]) == 0
    assert Decimal(report["marks"][1]["dividend_receivable"]) == 10
    assert Decimal(report["marks"][2]["cash"]) == 10
    assert Decimal(report["marks"][2]["dividend_receivable"]) == 0


def test_scheduled_payment_without_paid_evidence_remains_receivable():
    action = _action("dividend", Decimal("1"), payment_at=START + timedelta(days=2))
    report = _account([100, 99, 99], [action])
    assert Decimal(report["marks"][-1]["cash"]) == 0
    assert Decimal(report["marks"][-1]["dividend_receivable"]) == 10


def test_reverse_split_preserves_fractional_entitlement():
    report = _account([100, 1000], [_action("split", Decimal("0.1"))], shares="11")
    assert Decimal(report["marks"][-1]["shares"]) == Decimal("1.1")
    assert Decimal(report["marks"][-1]["equity"]) == 1100


def test_delisting_requires_explicit_settlement_even_if_zero():
    with pytest.raises(ValueError, match="unresolved"):
        _account([100, 100], [_action("delisting", None)])
    report = _account([100, 100], [_action("delisting", Decimal("0"))])
    assert Decimal(report["marks"][-1]["equity"]) == 0
    assert Decimal(report["marks"][-1]["shares"]) == 0


def test_late_action_and_duplicate_effective_time_block_valuation():
    with pytest.raises(ValueError, match="unavailable"):
        _account([100, 50], [_action("split", Decimal("2"), observed_at=START + timedelta(days=2))])
    with pytest.raises(ValueError, match="unambiguous"):
        _account([100, 50], [_action("split", Decimal("2")),
                            _action("dividend", Decimal("1"), event_id="action-2",
                                    payment_at=START + timedelta(days=3))])


def test_benchmark_comparison_requires_exact_gold_and_starting_equity():
    holding = _account([100, 50], [_action("split", Decimal("2"))])
    strategy = {
        "schema": "p4-research-evaluation-v1", "ticker": "AAA", "initial_equity": "1000",
        "replay_run_id": "fixture-run", "equity_by_session": [
            {**row, "equity": "990"} for row in holding["marks"]
        ],
    }
    compared = compare_holding_benchmark(strategy=strategy, holding=holding)
    assert Decimal(compared["excess_total_return"]) == Decimal("-0.01")
    assert compared["performance_claim_eligible"] is False
    changed = {**strategy, "initial_equity": "2000"}
    with pytest.raises(ValueError, match="equal positive"):
        compare_holding_benchmark(strategy=changed, holding=holding)
    strategy["equity_by_session"][-1]["event_id"] = "different"
    with pytest.raises(ValueError, match="lineage"):
        compare_holding_benchmark(strategy=strategy, holding=holding)
