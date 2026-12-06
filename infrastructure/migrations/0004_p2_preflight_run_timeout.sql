-- Track incomplete delivery runs without changing the P1 event contract.
ALTER TABLE public.data_quality_runs
    ADD COLUMN last_activity_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ADD COLUMN failure_reason varchar(64);

CREATE INDEX idx_p2_quality_running_activity
    ON public.data_quality_runs (last_activity_at)
    WHERE status = 'running';
