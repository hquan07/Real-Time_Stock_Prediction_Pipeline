"""Reproducible cost sensitivity for approved P4 rehearsal assumptions."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from math import sqrt

import numpy as np

from stock_pipeline.p4.backtest import _amount, run_research_backtest
from stock_pipeline.p4.contracts import Decision, GoldBar
from stock_pipeline.p4.owner_policy import load_owner_rehearsal_policy


def summarize_equity(equity: list[Decimal]) -> dict:
    """Measure a daily marked equity curve with an initial cash observation."""
    values = np.asarray([float(value) for value in equity])
    if len(values) < 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Metrics require finite positive equity observations")
    returns = values[1:] / values[:-1] - 1
    drawdowns = values / np.maximum.accumulate(values) - 1
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else None
    return {
        "total_return": float(values[-1] / values[0] - 1),
        "max_drawdown": float(drawdowns.min()),
        "daily_return_observations": len(returns),
        "annualized_volatility": volatility * sqrt(252) if volatility is not None else None,
        "annualized_sharpe_zero_risk_free": (
            float(returns.mean() / volatility * sqrt(252))
            if volatility is not None and volatility > 0 else None
        ),
    }


def evaluate_research_replay(*, bars: list[GoldBar], decisions: list[Decision],
                             config, bootstrap_samples: int = 2000, seed: int = 42) -> dict:
    """Report costed replay metrics and an explicitly unapproved price benchmark."""
    if type(bootstrap_samples) is not int or not 100 <= bootstrap_samples <= 100000:
        raise ValueError("Use 100 to 100000 bootstrap samples")
    replay = run_research_backtest(bars=bars, decisions=decisions, config=config)
    cash, shares = config.initial_cash, Decimal(0)
    fills = {event["fill_session"]: event for event in replay["events"] if event["fill_session"]}
    curve = [config.initial_cash]
    for bar in bars:
        if bar.session.isoformat() in fills:
            fill = fills[bar.session.isoformat()]
            cash, shares = Decimal(fill["cash_after"]), Decimal(fill["shares_after"])
        curve.append(cash + shares * Decimal(str(bar.close)))
    # Use the same completed sessions for strategy and benchmarks.
    # This reference is a frictionless price index. A costed investable
    # benchmark requires the outstanding owner accounting/friction decision.
    first_open = Decimal(str(bars[1].open))
    benchmark = [config.initial_cash, config.initial_cash]
    benchmark.extend(config.initial_cash * Decimal(str(bar.close)) / first_open for bar in bars[1:])
    strategy_returns = np.diff(np.log(np.asarray(curve, dtype=float)))
    benchmark_returns = np.diff(np.log(np.asarray(benchmark, dtype=float)))
    excess = strategy_returns - benchmark_returns
    block_size = min(5, len(excess))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap_samples if len(excess) >= 10 else 0):
        starts = rng.integers(0, len(excess), size=(len(excess) + block_size - 1) // block_size)
        indices = np.concatenate([(start + np.arange(block_size)) % len(excess) for start in starts])[:len(excess)]
        samples.append(float(excess[indices].mean()))
    return {
        "schema": "p4-research-evaluation-v1",
        "replay_run_id": replay["run_id"], "ticker": replay["ticker"],
        "research_only": True, "performance_claim_eligible": False,
        "strategy": summarize_equity(curve),
        "initial_equity": str(config.initial_cash),
        "benchmarks": {
            "cash_zero_return": summarize_equity([config.initial_cash] * len(curve)),
            "frictionless_buy_and_hold_price_reference": summarize_equity(benchmark),
        },
        "benchmark_approved": False,
        "equity_by_session": [
            {"session": bar.session.isoformat(), "equity": str(value),
             "event_id": bar.event_id, "quality_run_id": bar.quality_run_id}
            for bar, value in zip(bars, curve[1:])
        ],
        "commission_total": str(sum(Decimal(event["commission"]) for event in replay["events"])),
        "fills": len(fills),
        "no_signal_decisions": sum(item.state.value == "NO_SIGNAL" for item in decisions),
        "paired_block_bootstrap": {
            "samples": len(samples), "seed": seed, "block_sessions": block_size,
            "status": "computed" if samples else "insufficient_sessions",
            "mean_daily_log_excess_ci_95": (
                [float(value) for value in np.quantile(samples, [0.025, 0.975])] if samples else None
            ),
            "sessions": len(excess),
        },
    }


def compare_holding_benchmark(*, strategy: dict, holding: dict) -> dict:
    """Compare one exact Gold window under the approved research accounting."""
    from stock_pipeline.p4.owner_policy import load_holding_reference_policy

    approval = load_holding_reference_policy()
    if strategy.get("schema") != "p4-research-evaluation-v1" or (
        holding.get("schema") != "p4-holding-accounting-research-v1"
        or holding.get("accounting_policy_decision_id") != approval["decision_id"]
        or holding.get("accounting_policy_approved") is not True
        or strategy.get("ticker") != holding.get("ticker")
    ):
        raise ValueError("Strategy and approved holding benchmark must share a symbol")
    strategy_marks, holding_marks = strategy["equity_by_session"], holding["marks"]
    keys = ("session", "event_id", "quality_run_id")
    if [tuple(row[key] for key in keys) for row in strategy_marks] != [
        tuple(row[key] for key in keys) for row in holding_marks
    ] or not strategy_marks:
        raise ValueError("Benchmark Gold lineage or sessions differ from strategy")
    initial = _amount(strategy["initial_equity"], "initial_equity")
    if initial <= 0 or initial != _amount(holding["initial_equity_at_first_open"], "holding_initial_equity"):
        raise ValueError("Benchmark and strategy must have equal positive starting equity")
    strategy_return = _amount(strategy_marks[-1]["equity"], "strategy_equity") / initial - 1
    holding_return = _amount(holding_marks[-1]["equity"], "holding_equity") / initial - 1
    return {
        "schema": "p4-research-benchmark-comparison-v1",
        "ticker": strategy["ticker"], "strategy_run_id": strategy["replay_run_id"],
        "accounting_policy_decision_id": approval["decision_id"],
        "strategy_total_return": str(strategy_return),
        "holding_total_return": str(holding_return),
        "excess_total_return": str(strategy_return - holding_return),
        "sessions": [row["session"] for row in strategy_marks],
        "research_only": True, "performance_claim_eligible": False,
        "investable_benchmark_friction_approved": False,
    }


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
                "evaluation": evaluate_research_replay(
                    bars=bars, decisions=decisions, config=scenario,
                ),
        })
    return {
        "policy_decision_id": policy["decision_id"],
        "research_only": True, "performance_claim_eligible": False,
        "scenarios": scenarios,
    }
