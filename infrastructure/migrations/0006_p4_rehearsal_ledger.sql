-- P4 rehearsal audit only. There is no broker-order or published-signal path.
CREATE TABLE public.p4_rehearsal_runs (
    run_id varchar(96) PRIMARY KEY,
    contract_version varchar(64) NOT NULL
        CHECK (contract_version = 'p4-eod-research-v1'),
    data_fingerprint_sha256 char(64) NOT NULL,
    model_version varchar(128) NOT NULL,
    rule_version varchar(128) NOT NULL,
    risk_policy_version varchar(128) NOT NULL,
    research_only boolean NOT NULL DEFAULT true CHECK (research_only),
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE public.p4_rehearsal_events (
    event_hash char(64) PRIMARY KEY,
    run_id varchar(96) NOT NULL REFERENCES public.p4_rehearsal_runs(run_id),
    sequence integer NOT NULL CHECK (sequence >= 0),
    event_type varchar(32) NOT NULL CHECK (event_type IN (
        'decision', 'risk', 'hypothetical_order', 'hypothetical_fill',
        'manual_override', 'incident', 'seal'
    )),
    idempotency_key varchar(200) NOT NULL UNIQUE,
    previous_hash char(64),
    payload jsonb NOT NULL CHECK ((payload->'research_only' = 'true'::jsonb) IS TRUE),
    recorded_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, sequence)
);
CREATE INDEX idx_p4_rehearsal_events_run
    ON public.p4_rehearsal_events (run_id, sequence);
