"""Pure P4 paper-risk rehearsal; no orders, accounts or approvals are written."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal

from stock_pipeline.p4.backtest import _amount
from stock_pipeline.p4.contracts import Decision, SignalState, _aware


@dataclass(frozen=True)
class PaperRiskPolicy:
    version: str
    max_order_notional: Decimal
    max_symbol_fraction: Decimal
    max_sector_fraction: Decimal
    max_gross_fraction: Decimal
    max_daily_loss_fraction: Decimal
    max_gold_age: timedelta
    max_model_age: timedelta
    manual_approval_required: bool

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("Risk policy needs a version")
        for name in (
            "max_order_notional", "max_symbol_fraction", "max_sector_fraction",
            "max_gross_fraction", "max_daily_loss_fraction",
        ):
            object.__setattr__(self, name, _amount(getattr(self, name), name))
        if self.max_order_notional <= 0 or not all(
            0 < getattr(self, name) <= 1 for name in (
                "max_symbol_fraction", "max_sector_fraction", "max_gross_fraction",
            )
        ) or not 0 < self.max_daily_loss_fraction < 1 or (
            self.max_gold_age <= timedelta(0) or self.max_model_age <= timedelta(0)
        ) or not isinstance(self.manual_approval_required, bool):
            raise ValueError("Risk policy requires explicit bounded limits")


@dataclass(frozen=True)
class PaperRiskSnapshot:
    ticker: str
    observed_at: datetime
    gold_available_at: datetime
    model_approved_at: datetime
    approval_id: str | None
    approval_at: datetime | None
    kill_switch: bool
    equity: Decimal
    day_start_equity: Decimal
    cash: Decimal
    symbol_notional: Decimal
    sector_notional: Decimal
    gross_notional: Decimal

    def __post_init__(self) -> None:
        for name in ("observed_at", "gold_available_at", "model_approved_at"):
            _aware(getattr(self, name), name)
        if self.approval_at is not None:
            _aware(self.approval_at, "approval_at")
        if not self.ticker or not isinstance(self.kill_switch, bool):
            raise ValueError("Risk snapshot needs a symbol and kill switch state")
        for name in (
            "equity", "day_start_equity", "cash", "symbol_notional",
            "sector_notional", "gross_notional",
        ):
            object.__setattr__(self, name, _amount(getattr(self, name), name))
        if self.equity <= 0 or self.day_start_equity <= 0 or any(
            getattr(self, name) < 0 for name in (
                "cash", "symbol_notional", "sector_notional", "gross_notional",
            )
        ):
            raise ValueError("Risk snapshot has invalid account amounts")


@dataclass(frozen=True)
class RiskAssessment:
    policy_version: str
    ticker: str
    as_of_session: str
    evaluated_at: datetime
    original_state: SignalState
    final_state: SignalState
    reason_code: str
    proposed_notional: Decimal
    research_only: bool = True


def gate_paper_decision(
    *, decision: Decision, snapshot: PaperRiskSnapshot,
    policy: PaperRiskPolicy, proposed_notional: Decimal,
) -> tuple[Decision, RiskAssessment]:
    """Fail closed before hypothetical order creation; return an audit event."""
    amount = _amount(proposed_notional, "proposed_notional")
    if amount < 0:
        raise ValueError("Proposed notional cannot be negative")
    if decision.ticker != snapshot.ticker or snapshot.observed_at != decision.signal_time:
        raise ValueError("Risk snapshot does not match decision time and symbol")
    reason = "approved_for_research"
    if decision.state not in {SignalState.BUY, SignalState.SELL}:
        reason = "no_order_requested"
    elif amount == 0:
        reason = "zero_order_notional"
    elif snapshot.kill_switch:
        reason = "kill_switch"
    elif snapshot.gold_available_at > decision.signal_time or (
        decision.signal_time - snapshot.gold_available_at > policy.max_gold_age
    ):
        reason = "stale_gold"
    elif snapshot.model_approved_at > decision.signal_time or (
        decision.signal_time - snapshot.model_approved_at > policy.max_model_age
    ):
        reason = "stale_model"
    elif snapshot.equity <= snapshot.day_start_equity * (
        1 - policy.max_daily_loss_fraction
    ):
        reason = "daily_loss_limit"
    elif policy.manual_approval_required and (
        not snapshot.approval_id or snapshot.approval_at is None or
        snapshot.approval_at > decision.signal_time
    ):
        reason = "manual_approval_missing"
    elif amount > policy.max_order_notional:
        reason = "order_size_limit"
    elif decision.state == SignalState.BUY and amount > snapshot.cash:
        reason = "insufficient_cash"
    elif decision.state == SignalState.BUY and (
        snapshot.symbol_notional + amount > policy.max_symbol_fraction * snapshot.equity
    ):
        reason = "symbol_exposure_limit"
    elif decision.state == SignalState.BUY and (
        snapshot.sector_notional + amount > policy.max_sector_fraction * snapshot.equity
    ):
        reason = "sector_exposure_limit"
    elif decision.state == SignalState.BUY and (
        snapshot.gross_notional + amount > policy.max_gross_fraction * snapshot.equity
    ):
        reason = "gross_exposure_limit"
    gated = decision if reason in {"approved_for_research", "no_order_requested"} else replace(
        decision, state=SignalState.NO_SIGNAL,
        reason_code=f"paper_risk_{reason}", eligible_fill_session=None,
    )
    assessment = RiskAssessment(
        policy_version=policy.version, ticker=decision.ticker,
        as_of_session=decision.as_of_session.isoformat(),
        evaluated_at=decision.signal_time, original_state=decision.state,
        final_state=gated.state, reason_code=reason,
        proposed_notional=amount,
    )
    return gated, assessment
