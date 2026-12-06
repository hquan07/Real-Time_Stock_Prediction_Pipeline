"""Deterministic, long-only EOD research replay with explicit frictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_FLOOR
from hashlib import sha256
import json

from stock_pipeline.p4.contracts import CONTRACT_VERSION, Decision, GoldBar, SignalState


def _amount(value, name: str) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: Decimal
    order_notional: Decimal
    commission_bps: Decimal
    slippage_bps: Decimal
    max_volume_fraction: Decimal
    max_position_fraction: Decimal
    lot_size: int

    def __post_init__(self) -> None:
        for name in (
            "initial_cash", "order_notional", "commission_bps", "slippage_bps",
            "max_volume_fraction", "max_position_fraction",
        ):
            object.__setattr__(self, name, _amount(getattr(self, name), name))
        if self.initial_cash <= 0 or self.order_notional <= 0 or (
            self.commission_bps < 0 or self.slippage_bps < 0
        ) or self.commission_bps >= 10000 or self.slippage_bps >= 10000 or (
            not 0 < self.max_volume_fraction <= 1
        ) or not 0 < self.max_position_fraction <= 1 or (
            isinstance(self.lot_size, bool) or not isinstance(self.lot_size, int)
            or self.lot_size < 1
        ):
            raise ValueError("Backtest needs explicit positive cash and bounded costs/limits")


def _lots(quantity: Decimal, size: int) -> Decimal:
    if quantity <= 0:
        return Decimal(0)
    lot = Decimal(size)
    return (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot


def run_research_backtest(
    *, bars: list[GoldBar], decisions: list[Decision], config: BacktestConfig,
) -> dict:
    """Replay next-session open fills; return an immutable-in-memory audit report."""
    if len(bars) < 2 or not decisions:
        raise ValueError("Backtest needs ordered bars and decisions")
    sessions = [bar.session for bar in bars]
    if len(set(sessions)) != len(sessions) or sessions != sorted(sessions) or (
        len({bar.ticker for bar in bars}) != 1
    ) or any(not bar.action_clean for bar in bars):
        raise ValueError("Backtest needs one ordered action-clean Gold series")
    if any(bar.available_at >= next_bar.open_at for bar, next_bar in zip(bars, bars[1:])):
        raise ValueError("Gold was not available before the next session open")
    if len({item.as_of_session for item in decisions}) != len(decisions) or (
        [item.as_of_session for item in decisions] != sorted(
            item.as_of_session for item in decisions
        )
    ):
        raise ValueError("Decisions must be unique and ordered")

    indexed = {bar.session: index for index, bar in enumerate(bars)}
    events = []
    cash = config.initial_cash
    shares = Decimal(0)
    for item in decisions:
        if not item.research_only or item.ticker != bars[0].ticker or (
            item.as_of_session not in indexed
        ):
            raise ValueError("Decision does not belong to this Gold research run")
        index = indexed[item.as_of_session]
        if index + 1 >= len(bars):
            raise ValueError("Decision has no later eligible fill bar")
        current, future = bars[index], bars[index + 1]
        if item.target_session != future.session or item.signal_time >= future.open_at or (
            item.state != SignalState.NO_SIGNAL and (
                item.signal_time < current.available_at or item.data_cutoff is None or
                item.data_cutoff < current.available_at
            )
        ) or item.gold_event_id != current.event_id or (
            item.quality_run_id != current.quality_run_id
        ):
            raise ValueError("Decision used unavailable or mismatched Gold")
        if item.state in {SignalState.BUY, SignalState.SELL} and (
            item.eligible_fill_session != future.session
        ):
            raise ValueError("Directional decision must fill at the next session")
        event = {
            "as_of_session": item.as_of_session.isoformat(),
            "signal_time": item.signal_time.isoformat(),
            "state": item.state.value,
            "reason_code": item.reason_code,
            "rule_version": item.rule_version,
            "model_version": item.model_version,
            "feature_version": item.feature_version,
            "dataset_fingerprint_sha256": item.dataset_fingerprint_sha256,
            "code_sha": item.code_sha,
            "gold_event_id": item.gold_event_id,
            "quality_run_id": item.quality_run_id,
            "target_session": item.target_session.isoformat(),
            "fill_session": None, "fill_at": None, "quantity": "0",
            "execution_price": None, "commission": "0",
        }
        if item.state in {SignalState.BUY, SignalState.SELL}:
            slip = config.slippage_bps / Decimal(10000)
            fee_rate = config.commission_bps / Decimal(10000)
            fill_price = _amount(future.open, "open") * (
                1 + slip if item.state == SignalState.BUY else 1 - slip
            )
            # The fill day's total volume is unknown at its open. Size from
            # the last completed session's volume instead.
            volume_cap = Decimal(current.volume) * config.max_volume_fraction
            notional_cap = config.order_notional / fill_price
            if item.state == SignalState.BUY:
                equity = cash + shares * fill_price
                room = max(
                    Decimal(0),
                    (config.max_position_fraction * equity - shares * fill_price)
                    / fill_price,
                )
                quantity = _lots(min(
                    notional_cap, volume_cap, cash / (fill_price * (1 + fee_rate)), room,
                ), config.lot_size)
                commission = quantity * fill_price * fee_rate
                cash -= quantity * fill_price + commission
                shares += quantity
            else:
                quantity = _lots(min(shares, notional_cap, volume_cap), config.lot_size)
                commission = quantity * fill_price * fee_rate
                cash += quantity * fill_price - commission
                shares -= quantity
            if quantity > 0:
                event.update({
                    "fill_session": future.session.isoformat(),
                    "fill_at": future.open_at.isoformat(),
                    "quantity": str(quantity),
                    "execution_price": str(fill_price),
                    "commission": str(commission),
                })
            else:
                event["reason_code"] = "order_blocked_by_cash_position_or_liquidity"
        event["cash_after"] = str(cash)
        event["shares_after"] = str(shares)
        events.append(event)

    canonical = json.dumps({
        "bars": [asdict(bar) for bar in bars],
        "decisions": [asdict(item) for item in decisions],
        "config": asdict(config),
    }, sort_keys=True, separators=(",", ":"), default=str)
    return {
        "schema": CONTRACT_VERSION,
        "run_id": "p4-research-" + sha256(canonical.encode()).hexdigest()[:24],
        "ticker": bars[0].ticker,
        "research_only": True,
        "performance_claim_eligible": False,
        "cost_assumptions_approved": False,
        "events": events,
        "final_cash": str(cash),
        "final_shares": str(shares),
        "final_equity_at_last_close": str(cash + shares * _amount(bars[-1].close, "close")),
    }
