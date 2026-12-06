"""Approved P4 rehearsal assumptions; release and strategy gates stay closed."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path

from stock_pipeline.p4.backtest import BacktestConfig
from stock_pipeline.p4.paper_risk import PaperRiskPolicy


POLICY_PATH = Path(__file__).with_name("p4_owner_policy.json")
POLICY_VERSION = "p4-paper-rehearsal-policy-v1"


def load_holding_reference_policy() -> dict:
    record, _, _ = load_owner_rehearsal_policy()
    approval = record.get("holding_reference_accounting")
    if approval != {
        "decision_id": "P4-OWNER-2026-12-06-02", "approved_on": "2026-12-06",
        "approved_by": "repository_owner", "scope": "research_benchmark",
        "split": "multiply_quantity_retain_fractional_entitlement",
        "dividend": "receivable_until_confirmed_payment",
        "delisting": "explicit_settlement_or_block",
    }:
        raise ValueError("Holding reference accounting requires the approved research policy")
    return approval


def load_owner_rehearsal_policy() -> tuple[dict, BacktestConfig, PaperRiskPolicy]:
    """Load only the approved rehearsal parameters, never open paper mode."""
    record = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if record.get("version") != POLICY_VERSION or (
        record.get("decision_id") != "P4-OWNER-2026-12-05-01"
    ) or record.get("owner_approved_on") != "2026-12-05" or any(
        record.get(name) is not False for name in (
            "paper_pilot_enabled", "signal_publication_enabled",
            "broker_orders_enabled", "independent_review_approved",
            "promotion_threshold_approved", "action_delisting_accounting_approved",
        )
    ) or record.get("price_basis") != "raw_price_return" or (
        record.get("execution") != "next_eligible_xnys_open"
    ) or record.get("corporate_actions") != "exclude_any_action_in_34_bar_indicator_window":
        raise ValueError("P4 owner policy cannot open a release gate")
    account = record["virtual_account"]
    friction = record["friction_and_size"]
    risk = record["paper_risk"]
    if account != {
        "currency": "USD", "initial_cash": "100000", "long_only": True,
        "lot_size": 1,
    } or friction != {
        "order_notional": "1000", "commission_bps": "10",
        "slippage_bps": "10", "max_previous_volume_fraction": "0.01",
        "max_symbol_fraction": "0.05",
        "cost_sensitivity_multipliers": ["0.5", "1", "2"],
    } or risk != {
        "max_sector_fraction": "0.20", "max_gross_fraction": "0.50",
        "max_daily_loss_fraction": "0.02", "max_gold_age_seconds": 43200,
        "max_model_age_seconds": 604800, "manual_approval_required": True,
        "kill_switch_default_on": True,
    } or record.get("minimum_paper_weeks") != 12:
        raise ValueError("P4 owner policy assumptions changed without review")
    backtest = BacktestConfig(
        initial_cash=Decimal(account["initial_cash"]),
        order_notional=Decimal(friction["order_notional"]),
        commission_bps=Decimal(friction["commission_bps"]),
        slippage_bps=Decimal(friction["slippage_bps"]),
        max_volume_fraction=Decimal(friction["max_previous_volume_fraction"]),
        max_position_fraction=Decimal(friction["max_symbol_fraction"]),
        lot_size=account["lot_size"],
    )
    paper_risk = PaperRiskPolicy(
        version=POLICY_VERSION,
        max_order_notional=Decimal(friction["order_notional"]),
        max_symbol_fraction=Decimal(friction["max_symbol_fraction"]),
        max_sector_fraction=Decimal(risk["max_sector_fraction"]),
        max_gross_fraction=Decimal(risk["max_gross_fraction"]),
        max_daily_loss_fraction=Decimal(risk["max_daily_loss_fraction"]),
        max_gold_age=timedelta(seconds=risk["max_gold_age_seconds"]),
        max_model_age=timedelta(seconds=risk["max_model_age_seconds"]),
        manual_approval_required=risk["manual_approval_required"],
    )
    return record, backtest, paper_risk
