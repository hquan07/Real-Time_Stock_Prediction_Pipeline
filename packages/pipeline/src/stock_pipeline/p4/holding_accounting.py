"""Explicit corporate-action accounting for an isolated buy-and-hold reference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json

from stock_pipeline.p4.backtest import _amount
from stock_pipeline.p4.contracts import GoldBar, _aware


@dataclass(frozen=True)
class HoldingAction:
    event_id: str
    ticker: str
    kind: str
    effective_at: datetime
    observed_at: datetime
    source_reference: str
    amount: Decimal | None
    payment_at: datetime | None = None
    payment_observed_at: datetime | None = None
    payment_source_reference: str | None = None

    def __post_init__(self):
        for name in ("effective_at", "observed_at"):
            _aware(getattr(self, name), name)
        if not all((self.event_id, self.ticker, self.source_reference)) or self.kind not in {
            "split", "dividend", "delisting",
        }:
            raise ValueError("Action needs a unique event, symbol, kind and source reference")
        if self.amount is not None:
            object.__setattr__(self, "amount", _amount(self.amount, "amount"))
        if self.kind == "split" and (self.amount is None or self.amount <= 0):
            raise ValueError("Split ratio must be positive")
        if self.kind == "dividend" and (self.amount is None or self.amount < 0 or self.payment_at is None):
            raise ValueError("Dividend needs a nonnegative per-share amount and payment time")
        if self.kind == "delisting" and self.amount is not None and self.amount < 0:
            raise ValueError("Delisting settlement cannot be negative")
        if self.payment_at is not None:
            _aware(self.payment_at, "payment_at")
            if self.kind != "dividend" or self.payment_at < self.effective_at:
                raise ValueError("Payment time must follow the dividend entitlement")
        if self.payment_observed_at is not None:
            _aware(self.payment_observed_at, "payment_observed_at")
            if self.payment_at is None or self.payment_observed_at < self.payment_at or not self.payment_source_reference:
                raise ValueError("Payment observation needs an actual payment time and source reference")
        elif self.payment_source_reference is not None:
            raise ValueError("Payment source needs an observation time")


def account_holding(*, bars: list[GoldBar], actions: list[HoldingAction],
                    initial_shares: Decimal, initial_cash: Decimal,
                    initial_at: datetime) -> dict:
    """Mark one frozen holding; require explicit action and delisting evidence."""
    _aware(initial_at, "initial_at")
    from stock_pipeline.p4.owner_policy import load_holding_reference_policy

    approval = load_holding_reference_policy()
    shares = _amount(initial_shares, "initial_shares")
    cash = _amount(initial_cash, "initial_cash")
    if shares < 0 or cash < 0 or not bars or len({bar.ticker for bar in bars}) != 1:
        raise ValueError("Holding requires one symbol and nonnegative balances")
    initial_equity = cash + shares * _amount(bars[0].open, "initial_open")
    if initial_equity <= 0:
        raise ValueError("Holding needs positive opening equity")
    sessions = [bar.session for bar in bars]
    if sessions != sorted(set(sessions)) or initial_at > bars[0].open_at:
        raise ValueError("Holding must be frozen before its first open with ordered unique sessions")
    if any(bar.available_at >= later.available_at for bar, later in zip(bars, bars[1:])):
        raise ValueError("Gold valuation timestamps must increase")
    effective = [event.effective_at for event in actions]
    if effective != sorted(set(effective)) or len({event.event_id for event in actions}) != len(actions):
        raise ValueError("Actions need unique IDs and unambiguous increasing effective times")
    if any(event.ticker != bars[0].ticker or event.effective_at <= initial_at for event in actions):
        raise ValueError("Actions must belong to the holding and follow its initial state")
    receivables = []
    marks = []
    entries = []
    pending = 0
    delisted = False
    for bar in bars:
        while pending < len(actions) and actions[pending].effective_at <= bar.available_at:
            action = actions[pending]
            if action.observed_at > bar.available_at:
                raise ValueError(f"Action evidence unavailable at valuation: {action.event_id}")
            if delisted:
                raise ValueError("Cannot apply another action after final delisting settlement")
            if action.kind == "split":
                shares *= action.amount
            elif action.kind == "dividend":
                receivables.append({
                    "event_id": action.event_id, "payment_at": action.payment_at,
                    "payment_observed_at": action.payment_observed_at,
                    "payment_source_reference": action.payment_source_reference,
                    "amount": shares * action.amount,
                })
            else:
                if action.amount is None:
                    raise ValueError(f"Delisting settlement is unresolved: {action.event_id}")
                cash += shares * action.amount
                shares = Decimal(0)
                delisted = True
            entries.append({
                "event_id": action.event_id, "kind": action.kind,
                "effective_at": action.effective_at.isoformat(),
                "observed_at": action.observed_at.isoformat(),
                "source_reference": action.source_reference,
                "amount_per_share_or_split_ratio": str(action.amount),
                "payment_at": action.payment_at.isoformat() if action.payment_at else None,
                "shares_after": str(shares), "cash_after": str(cash),
            })
            pending += 1
        due = [item for item in receivables if item["payment_observed_at"] is not None
               and item["payment_observed_at"] <= bar.available_at]
        for item in due:
            cash += item["amount"]
            entries.append({
                "event_id": item["event_id"], "kind": "dividend_payment",
                "payment_at": item["payment_at"].isoformat(), "amount": str(item["amount"]),
                "payment_observed_at": item["payment_observed_at"].isoformat(),
                "source_reference": item["payment_source_reference"],
                "cash_after": str(cash),
            })
        paid_ids = {item["event_id"] for item in due}
        receivables = [item for item in receivables if item["event_id"] not in paid_ids]
        owed = sum((item["amount"] for item in receivables), Decimal(0))
        marks.append({
            "session": bar.session.isoformat(), "valuation_at": bar.available_at.isoformat(),
            "event_id": bar.event_id, "quality_run_id": bar.quality_run_id,
            "cash": str(cash), "shares": str(shares), "dividend_receivable": str(owed),
            "raw_close": str(bar.close),
            "equity": str(cash + owed + shares * _amount(bar.close, "close")),
        })
    if pending != len(actions):
        raise ValueError("Action is beyond the final valuation window")
    report = {
        "schema": "p4-holding-accounting-research-v1",
        "ticker": bars[0].ticker, "initial_at": initial_at.isoformat(),
        "initial_cash": str(initial_cash), "initial_shares": str(initial_shares),
        "fractional_shares": "retained_as_entitlement",
        "research_only": True, "performance_claim_eligible": False,
        "initial_equity_at_first_open": str(initial_equity),
        "accounting_policy_approved": True,
        "accounting_policy_decision_id": approval["decision_id"],
        "entries": entries, "marks": marks,
    }
    report["report_sha256"] = sha256(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    return report
