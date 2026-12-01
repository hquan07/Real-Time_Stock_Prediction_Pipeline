-- P2 materialization is separate from the legacy stock_prices_stream sink.
-- Spark JDBC appends replayable microbatch input here; the final Gold join is
-- transactional and deduplicated by event_id.
CREATE TABLE public.market_price_stream_stage (
    job_id varchar(100) NOT NULL,
    batch_id bigint NOT NULL,
    event_id char(64) NOT NULL,
    kafka_partition integer NOT NULL,
    kafka_offset bigint NOT NULL,
    schema_id integer NOT NULL,
    staged_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_p2_stage_job_batch
    ON public.market_price_stream_stage (job_id, batch_id);

CREATE TABLE public.market_price_stream_bars (
    event_id char(64) PRIMARY KEY REFERENCES public.market_price_gold_bars(event_id),
    source varchar(50) NOT NULL,
    symbol varchar(20) NOT NULL,
    interval varchar(10) NOT NULL,
    event_time_utc timestamptz NOT NULL,
    as_of_time timestamptz NOT NULL,
    open double precision NOT NULL,
    high double precision NOT NULL,
    low double precision NOT NULL,
    close double precision NOT NULL,
    volume bigint NOT NULL,
    quality_run_id varchar(128) NOT NULL REFERENCES public.data_quality_runs(run_id),
    kafka_partition integer NOT NULL,
    kafka_offset bigint NOT NULL,
    schema_id integer NOT NULL,
    first_job_id varchar(100) NOT NULL,
    materialized_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_p2_stream_bars_symbol_time
    ON public.market_price_stream_bars (symbol, event_time_utc DESC);

CREATE TABLE public.market_price_stream_batches (
    job_id varchar(100) NOT NULL,
    batch_id bigint NOT NULL,
    distinct_events integer NOT NULL,
    inserted_events integer NOT NULL,
    finished_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (job_id, batch_id)
);
