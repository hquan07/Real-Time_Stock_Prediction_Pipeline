"""Exercise P4 rehearsal storage against the disposable CI PostgreSQL."""

from __future__ import annotations

import psycopg2

from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.p4.rehearsal_ledger import (
    append_rehearsal_event, create_rehearsal_run, read_rehearsal_events,
    rehearsal_run_id,
)


LINEAGE = dict(
    data_fingerprint_sha256="b" * 64, model_version="fixture-model",
    rule_version="fixture-rule", risk_policy_version="fixture-risk",
)
RUN = rehearsal_run_id(**LINEAGE)


def rejects(action, message: str) -> None:
    try:
        action()
    except ValueError as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection containing {message}")


def main() -> None:
    arguments = dict(run_id=RUN, **LINEAGE)
    assert create_rehearsal_run(**arguments) == "created"
    assert create_rehearsal_run(**arguments) == "replayed"
    rejects(lambda: create_rehearsal_run(
        **{**arguments, "model_version": "different"},
    ), "identity or lineage")
    events = [
        ("decision", {"research_only": True, "state": "HOLD"}),
        ("risk", {"research_only": True, "reason": "no_order_requested"}),
        ("seal", {"research_only": True, "closed": True}),
    ]
    for sequence, (event_type, payload) in enumerate(events):
        arguments = dict(
            run_id=RUN, sequence=sequence, event_type=event_type,
            idempotency_key=f"fixture:{sequence}", payload=payload,
        )
        assert append_rehearsal_event(**arguments)["status"] == "created"
        assert append_rehearsal_event(**arguments)["status"] == "replayed"
    assert len(read_rehearsal_events(run_id=RUN)) == 3
    rejects(lambda: append_rehearsal_event(
        run_id=RUN, sequence=1, event_type="risk",
        idempotency_key="fixture:1",
        payload={"research_only": True, "reason": "changed"},
    ), "different content")
    rejects(lambda: append_rehearsal_event(
        run_id=RUN, sequence=3, event_type="incident",
        idempotency_key="fixture:3", payload={"research_only": True},
    ), "sealed")
    rejects(lambda: append_rehearsal_event(
        run_id=RUN, sequence=3, event_type="incident",
        idempotency_key="fixture:3", payload={"research_only": False},
    ), "research-only")
    with psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """UPDATE public.p4_rehearsal_events
                   SET payload = '{"research_only":true,"reason":"tampered"}'::jsonb
                   WHERE run_id = %s AND sequence = 1""",
                (RUN,),
            )
    rejects(lambda: read_rehearsal_events(run_id=RUN), "altered")
    print("P4 rehearsal ledger create/replay/seal/tamper checks passed")


if __name__ == "__main__":
    main()
