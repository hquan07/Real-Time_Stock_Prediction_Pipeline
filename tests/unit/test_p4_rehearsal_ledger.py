"""Rehearsal event boundaries reject live or malformed input before a DB call."""

import pytest

from stock_pipeline.p4.rehearsal_ledger import (
    _canonical_event, append_rehearsal_event, create_rehearsal_run,
    rehearsal_run_id,
)


RUN = "p4-rehearsal-" + "a" * 24


def test_event_hash_is_stable_for_order_independent_json():
    left = {"research_only": True, "state": "HOLD"}
    right = {"state": "HOLD", "research_only": True}
    assert _canonical_event(RUN, 0, "decision", None, left) == _canonical_event(
        RUN, 0, "decision", None, right,
    )
    assert _canonical_event(RUN, 1, "decision", None, left) != _canonical_event(
        RUN, 0, "decision", None, left,
    )
    assert rehearsal_run_id(
        data_fingerprint_sha256="b" * 64, model_version="model",
        rule_version="rule", risk_policy_version="risk",
    ) == rehearsal_run_id(
        risk_policy_version="risk", rule_version="rule",
        model_version="model", data_fingerprint_sha256="b" * 64,
    )


def test_invalid_rehearsal_identity_or_event_cannot_open_connection():
    def forbidden_connection():
        raise AssertionError("Database must not be touched")

    with pytest.raises(ValueError, match="identity or lineage"):
        create_rehearsal_run(
            run_id="bad", data_fingerprint_sha256="b" * 64,
            model_version="model", rule_version="rule", risk_policy_version="risk",
            connect=forbidden_connection,
        )
    for event_type, payload in (
        ("broker_order", {"research_only": True}),
        ("decision", {"research_only": False}),
    ):
        with pytest.raises(ValueError, match="research-only"):
            append_rehearsal_event(
                run_id=RUN, sequence=0, event_type=event_type,
                idempotency_key="fixture:0", payload=payload,
                connect=forbidden_connection,
            )
