"""Run the same P4 decision rule through an isolated paper-risk rehearsal."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal

from stock_pipeline.p4.contracts import (
    Decision, Forecast, IndicatorSnapshot, MarketContext, RuleConfig,
)
from stock_pipeline.p4.paper_risk import (
    PaperRiskPolicy, PaperRiskSnapshot, RiskAssessment, gate_paper_decision,
)
from stock_pipeline.p4.rehearsal_ledger import append_rehearsal_event
from stock_pipeline.p4.signals import decide


@dataclass(frozen=True)
class RehearsalEvaluation:
    decision: Decision
    risk: RiskAssessment


def evaluate_paper_rehearsal(
    *, forecast: Forecast | None, indicators: IndicatorSnapshot | None,
    context: MarketContext, rule: RuleConfig, snapshot: PaperRiskSnapshot,
    policy: PaperRiskPolicy, proposed_notional: Decimal,
) -> RehearsalEvaluation:
    """Return a gated decision for replay without writing or publishing it."""
    initial = decide(
        forecast=forecast, indicators=indicators, context=context, rule=rule,
    )
    gated, risk = gate_paper_decision(
        decision=initial, snapshot=snapshot, policy=policy,
        proposed_notional=proposed_notional,
    )
    return RehearsalEvaluation(decision=gated, risk=risk)


def _decision_payload(decision: Decision) -> dict:
    payload = asdict(decision)
    for field in ("as_of_session", "target_session", "eligible_fill_session"):
        if payload[field] is not None:
            payload[field] = payload[field].isoformat()
    for field in ("signal_time", "data_cutoff"):
        if payload[field] is not None:
            payload[field] = payload[field].isoformat()
    payload["state"] = decision.state.value
    return payload


def _risk_payload(risk: RiskAssessment) -> dict:
    payload = asdict(risk)
    payload["evaluated_at"] = risk.evaluated_at.isoformat()
    payload["original_state"] = risk.original_state.value
    payload["final_state"] = risk.final_state.value
    payload["proposed_notional"] = str(risk.proposed_notional)
    return payload


def record_paper_rehearsal(
    *, run_id: str, first_sequence: int, evaluation: RehearsalEvaluation,
    connect=None,
) -> tuple[dict, dict]:
    """Append decision and risk events; retry after interruption is idempotent."""
    if isinstance(first_sequence, bool) or not isinstance(first_sequence, int) or (
        first_sequence < 0
    ):
        raise ValueError("Invalid first rehearsal sequence")
    first = append_rehearsal_event(
        run_id=run_id, sequence=first_sequence, event_type="decision",
        idempotency_key=f"{run_id}:{first_sequence}:decision",
        payload=_decision_payload(evaluation.decision), connect=connect,
    )
    second = append_rehearsal_event(
        run_id=run_id, sequence=first_sequence + 1, event_type="risk",
        idempotency_key=f"{run_id}:{first_sequence + 1}:risk",
        payload=_risk_payload(evaluation.risk), connect=connect,
    )
    return first, second
