"""Paper-risk rehearsal blocks orders without losing decision audit lineage."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from stock_pipeline.p4.contracts import Decision, SignalState
from stock_pipeline.p4.paper_risk import (
    PaperRiskPolicy, PaperRiskSnapshot, gate_paper_decision,
)


UTC = timezone.utc
NOW = datetime(2026, 12, 3, 6, 20, tzinfo=UTC)


def _decision(state=SignalState.BUY):
    return Decision(
        ticker="AAA", as_of_session=date(2026, 12, 2),
        target_session=date(2026, 12, 3), signal_time=NOW,
        data_cutoff=NOW - timedelta(minutes=2), state=state,
        reason_code="fixture-rule", rule_version="fixture-rule-v1",
        model_version="fixture-model-v1", feature_version="p3-price-only-features-v1",
        dataset_fingerprint_sha256="a" * 64, code_sha="b" * 40,
        gold_event_id="event-1", quality_run_id="quality-1",
        predicted_return=0.02, uncertainty=None, uncertainty_validated=False,
        confidence=None, eligible_fill_session=(
            date(2026, 12, 3) if state in {SignalState.BUY, SignalState.SELL}
            else None
        ),
    )


def _policy(**changes):
    values = dict(
        version="fixture-risk-v1", max_order_notional=Decimal("100"),
        max_symbol_fraction=Decimal("0.2"),
        max_sector_fraction=Decimal("0.4"),
        max_gross_fraction=Decimal("0.6"),
        max_daily_loss_fraction=Decimal("0.05"),
        max_gold_age=timedelta(minutes=20), max_model_age=timedelta(days=30),
        manual_approval_required=True,
    )
    values.update(changes)
    return PaperRiskPolicy(**values)


def _snapshot(**changes):
    values = dict(
        ticker="AAA", observed_at=NOW,
        gold_available_at=NOW - timedelta(minutes=3),
        model_approved_at=NOW - timedelta(days=1),
        approval_id="fixture-approval", approval_at=NOW - timedelta(minutes=1),
        kill_switch=False, equity=Decimal("1000"),
        day_start_equity=Decimal("1000"), cash=Decimal("800"),
        symbol_notional=Decimal("50"), sector_notional=Decimal("100"),
        gross_notional=Decimal("200"),
    )
    values.update(changes)
    return PaperRiskSnapshot(**values)


def _gate(*, decision=None, snapshot=None, policy=None, amount=Decimal("100")):
    return gate_paper_decision(
        decision=decision or _decision(), snapshot=snapshot or _snapshot(),
        policy=policy or _policy(), proposed_notional=amount,
    )


def test_valid_research_order_and_non_order_states():
    decision, audit = _gate()
    assert decision.state == SignalState.BUY
    assert audit.reason_code == "approved_for_research"
    assert audit.research_only is True
    hold = _decision(SignalState.HOLD)
    result, audit = _gate(decision=hold, amount=0)
    assert result == hold
    assert audit.reason_code == "no_order_requested"


@pytest.mark.parametrize("changes,reason", [
    ({"kill_switch": True}, "kill_switch"),
    ({"gold_available_at": NOW - timedelta(minutes=21)}, "stale_gold"),
    ({"model_approved_at": NOW - timedelta(days=31)}, "stale_model"),
    ({"equity": Decimal("950")}, "daily_loss_limit"),
    ({"approval_id": None}, "manual_approval_missing"),
    ({"approval_at": NOW + timedelta(seconds=1)}, "manual_approval_missing"),
    ({"cash": Decimal("50")}, "insufficient_cash"),
    ({"symbol_notional": Decimal("150")}, "symbol_exposure_limit"),
    ({"sector_notional": Decimal("350")}, "sector_exposure_limit"),
    ({"gross_notional": Decimal("550")}, "gross_exposure_limit"),
])
def test_risk_blocks_directional_decisions_with_reason(changes, reason):
    decision = _decision()
    blocked, audit = _gate(snapshot=_snapshot(**changes))
    assert blocked.state == SignalState.NO_SIGNAL
    assert blocked.eligible_fill_session is None
    assert blocked.model_version == decision.model_version
    assert blocked.reason_code == f"paper_risk_{reason}"
    assert audit.original_state == SignalState.BUY
    assert audit.final_state == SignalState.NO_SIGNAL
    assert audit.reason_code == reason


def test_explicit_order_limit_and_snapshot_identity():
    blocked, audit = _gate(amount=Decimal("101"))
    assert blocked.state == SignalState.NO_SIGNAL
    assert audit.reason_code == "order_size_limit"
    with pytest.raises(ValueError, match="time and symbol"):
        _gate(snapshot=_snapshot(observed_at=NOW + timedelta(seconds=1)))
    with pytest.raises(ValueError, match="bounded limits"):
        _policy(max_daily_loss_fraction=0)
    with pytest.raises(ValueError, match="negative"):
        _gate(amount=-1)


def test_sell_reduces_exposure_but_still_obeys_kill_switch():
    sell = _decision(SignalState.SELL)
    over_limit = _snapshot(
        symbol_notional=Decimal("500"), sector_notional=Decimal("500"),
        gross_notional=Decimal("800"),
    )
    allowed, audit = _gate(decision=sell, snapshot=over_limit)
    assert allowed.state == SignalState.SELL
    assert audit.reason_code == "approved_for_research"
    blocked, audit = _gate(
        decision=sell, snapshot=replace(over_limit, kill_switch=True),
    )
    assert blocked.state == SignalState.NO_SIGNAL
    assert audit.reason_code == "kill_switch"
