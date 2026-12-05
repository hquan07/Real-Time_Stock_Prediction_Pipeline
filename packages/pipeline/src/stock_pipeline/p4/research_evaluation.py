"""Reproducible cost sensitivity for approved P4 rehearsal assumptions."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from stock_pipeline.p4.backtest import run_research_backtest
from stock_pipeline.p4.contracts import Decision, GoldBar
from stock_pipeline.p4.owner_policy import load_owner_rehearsal_policy


def run_approved_cost_sensitivity(
    *, bars: list[GoldBar], decisions: list[Decision],
) -> dict:
    """Replay half/base/double friction; never select or promote a strategy."""
    policy, config, _ = load_owner_rehearsal_policy()
    scenarios = []
    for raw_multiplier in policy["friction_and_size"]["cost_sensitivity_multipliers"]:
        multiplier = Decimal(raw_multiplier)
        scenario = replace(
            config, commission_bps=config.commission_bps * multiplier,
            slippage_bps=config.slippage_bps * multiplier,
        )
        report = run_research_backtest(
            bars=bars, decisions=decisions, config=scenario,
        )
        scenarios.append({
            "cost_multiplier": raw_multiplier,
            "commission_bps": str(scenario.commission_bps),
            "slippage_bps": str(scenario.slippage_bps),
            "run_id": report["run_id"],
            "final_equity_at_last_close": report["final_equity_at_last_close"],
        })
    return {
        "policy_decision_id": policy["decision_id"],
        "research_only": True, "performance_claim_eligible": False,
        "scenarios": scenarios,
    }
