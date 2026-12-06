"""Transactional, append-only P4 rehearsal ledger with a verified hash chain."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import re
from typing import Callable

from stock_pipeline.p4.contracts import CONTRACT_VERSION


RUN_PATTERN = re.compile(r"p4-rehearsal-[0-9a-f]{24}")
HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
EVENT_TYPES = frozenset({
    "decision", "risk", "hypothetical_order", "hypothetical_fill",
    "manual_override", "incident", "seal",
})


def rehearsal_run_id(
    *, data_fingerprint_sha256: str, model_version: str,
    rule_version: str, risk_policy_version: str,
) -> str:
    """Bind the rehearsal identity to the frozen data/model/rule/risk versions."""
    if not HASH_PATTERN.fullmatch(data_fingerprint_sha256) or not all((
        model_version, rule_version, risk_policy_version,
    )):
        raise ValueError("Invalid P4 rehearsal run lineage")
    canonical = json.dumps({
        "contract_version": CONTRACT_VERSION,
        "data_fingerprint_sha256": data_fingerprint_sha256,
        "model_version": model_version, "rule_version": rule_version,
        "risk_policy_version": risk_policy_version,
    }, sort_keys=True, separators=(",", ":"))
    return "p4-rehearsal-" + sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _connect():
    import psycopg2
    from stock_pipeline.config.settings import DatabaseSettings

    return psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())


def _canonical_event(
    run_id: str, sequence: int, event_type: str,
    previous_hash: str | None, payload: dict,
) -> str:
    body = json.dumps({
        "run_id": run_id, "sequence": sequence, "event_type": event_type,
        "previous_hash": previous_hash, "payload": payload,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(body.encode("utf-8")).hexdigest()


def create_rehearsal_run(
    *, run_id: str, data_fingerprint_sha256: str, model_version: str,
    rule_version: str, risk_policy_version: str,
    connect: Callable | None = None,
) -> str:
    """Create one immutable, research-only run; exact replay is accepted."""
    if not RUN_PATTERN.fullmatch(run_id) or run_id != rehearsal_run_id(
        data_fingerprint_sha256=data_fingerprint_sha256,
        model_version=model_version, rule_version=rule_version,
        risk_policy_version=risk_policy_version,
    ):
        raise ValueError("Invalid P4 rehearsal run identity or lineage")
    expected = (
        CONTRACT_VERSION, data_fingerprint_sha256, model_version,
        rule_version, risk_policy_version,
    )
    with closing((connect or _connect)()) as connection, connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO public.p4_rehearsal_runs
                   (run_id, contract_version, data_fingerprint_sha256,
                    model_version, rule_version, risk_policy_version)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (run_id) DO NOTHING RETURNING run_id""",
                (run_id, *expected),
            )
            created = cursor.fetchone() is not None
            if not created:
                cursor.execute(
                    """SELECT contract_version, data_fingerprint_sha256,
                              model_version, rule_version, risk_policy_version
                       FROM public.p4_rehearsal_runs WHERE run_id = %s""",
                    (run_id,),
                )
                if tuple(cursor.fetchone()) != expected:
                    raise ValueError("Rehearsal run ID already has different lineage")
    return "created" if created else "replayed"


def append_rehearsal_event(
    *, run_id: str, sequence: int, event_type: str,
    idempotency_key: str, payload: dict, connect: Callable | None = None,
) -> dict:
    """Serialize per run, reject gaps/conflicts and all events after seal."""
    if not RUN_PATTERN.fullmatch(run_id) or (
        isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0
    ) or event_type not in EVENT_TYPES or not idempotency_key or (
        len(idempotency_key) > 200
    ) or not isinstance(payload, dict) or payload.get("research_only") is not True:
        raise ValueError("Invalid research-only P4 rehearsal event")
    # Validate before opening a transaction; the same canonical form is hashed.
    json.dumps(payload, sort_keys=True, allow_nan=False)
    from psycopg2.extras import Json

    with closing((connect or _connect)()) as connection, connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT run_id FROM public.p4_rehearsal_runs WHERE run_id = %s FOR UPDATE",
                (run_id,),
            )
            if cursor.fetchone() is None:
                raise ValueError("Rehearsal run does not exist")
            cursor.execute(
                """SELECT sequence, event_hash, event_type, idempotency_key,
                          previous_hash, payload
                   FROM public.p4_rehearsal_events
                   WHERE run_id = %s ORDER BY sequence DESC LIMIT 1""",
                (run_id,),
            )
            last = cursor.fetchone()
            if last and sequence <= last[0]:
                cursor.execute(
                    """SELECT event_hash, event_type, idempotency_key, payload
                       FROM public.p4_rehearsal_events
                       WHERE run_id = %s AND sequence = %s""",
                    (run_id, sequence),
                )
                existing = cursor.fetchone()
                if existing is None or (
                    existing[1], existing[2], existing[3]
                ) != (event_type, idempotency_key, payload):
                    raise ValueError("Rehearsal event sequence already has different content")
                return {"status": "replayed", "event_hash": existing[0]}
            expected_sequence = 0 if last is None else last[0] + 1
            if sequence != expected_sequence or (last and last[2] == "seal"):
                raise ValueError("Rehearsal event is out of order or run is sealed")
            previous_hash = last[1] if last else None
            event_hash = _canonical_event(
                run_id, sequence, event_type, previous_hash, payload,
            )
            cursor.execute(
                """INSERT INTO public.p4_rehearsal_events
                   (event_hash, run_id, sequence, event_type, idempotency_key,
                    previous_hash, payload)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (event_hash, run_id, sequence, event_type, idempotency_key,
                 previous_hash, Json(payload)),
            )
    return {"status": "created", "event_hash": event_hash}


def read_rehearsal_events(*, run_id: str, connect: Callable | None = None) -> list[dict]:
    """Read and verify the complete hash chain; detect missing or changed rows."""
    if not RUN_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid P4 rehearsal run ID")
    with closing((connect or _connect)()) as connection:
        connection.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT sequence, event_type, previous_hash, event_hash, payload
                   FROM public.p4_rehearsal_events
                   WHERE run_id = %s ORDER BY sequence""",
                (run_id,),
            )
            rows = cursor.fetchall()
    previous = None
    result = []
    for expected_sequence, (sequence, event_type, prior, event_hash, payload) in enumerate(rows):
        if sequence != expected_sequence or prior != previous or (
            _canonical_event(run_id, sequence, event_type, prior, payload) != event_hash
        ):
            raise ValueError("P4 rehearsal hash chain is incomplete or altered")
        result.append({
            "sequence": sequence, "event_type": event_type,
            "previous_hash": prior, "event_hash": event_hash,
            "payload": payload,
        })
        previous = event_hash
    return result
