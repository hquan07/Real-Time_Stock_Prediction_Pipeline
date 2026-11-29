"""Transactional, idempotent Gold join for a Spark JDBC microbatch."""

from __future__ import annotations

from contextlib import closing
import re

import psycopg2

from stock_pipeline.config.settings import DatabaseSettings


JOB_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,99}$")


def finalize_stage_batch(job_id: str, batch_id: int) -> tuple[int, int]:
    """Publish only passed Gold bars and remove this batch's stage rows.

    JDBC writes stage rows before this transaction. A crash before checkpoint
    may stage the same rows again; DISTINCT and the sink PK make replay safe.
    """
    if not JOB_ID_PATTERN.fullmatch(job_id) or batch_id < 0:
        raise ValueError("Invalid stream job ID or batch ID")
    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as connection, connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """WITH staged AS (
                     SELECT DISTINCT event_id FROM public.market_price_stream_stage
                     WHERE job_id = %s AND batch_id = %s
                   ), approved AS (
                     SELECT s.event_id FROM staged s
                     JOIN public.market_price_gold_bars g ON g.event_id = s.event_id
                     JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
                     WHERE q.status = 'passed'
                   )
                   SELECT (SELECT count(*) FROM staged),
                          (SELECT count(*) FROM approved)""",
                (job_id, batch_id),
            )
            total, approved = cursor.fetchone()
            if total == 0 or total != approved:
                raise RuntimeError(
                    f"Validated batch has {total} distinct events but {approved} passed Gold bars"
                )

            cursor.execute(
                """WITH chosen AS (
                     SELECT DISTINCT ON (event_id) event_id, kafka_partition,
                            kafka_offset, schema_id
                     FROM public.market_price_stream_stage
                     WHERE job_id = %s AND batch_id = %s
                     ORDER BY event_id, kafka_partition, kafka_offset
                   )
                   INSERT INTO public.market_price_stream_bars
                     (event_id, source, symbol, interval, event_time_utc,
                      as_of_time, open, high, low, close, volume,
                      quality_run_id, kafka_partition, kafka_offset,
                      schema_id, first_job_id)
                   SELECT g.event_id, g.source, g.symbol, g.interval,
                          g.event_time_utc, g.as_of_time, g.open, g.high,
                          g.low, g.close, g.volume, g.quality_run_id,
                          c.kafka_partition, c.kafka_offset, c.schema_id, %s
                   FROM chosen c
                   JOIN public.market_price_gold_bars g ON g.event_id = c.event_id
                   JOIN public.data_quality_runs q ON q.run_id = g.quality_run_id
                   WHERE q.status = 'passed'
                   ON CONFLICT (event_id) DO NOTHING""",
                (job_id, batch_id, job_id),
            )
            inserted = cursor.rowcount
            cursor.execute(
                """INSERT INTO public.market_price_stream_batches
                     (job_id, batch_id, distinct_events, inserted_events)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (job_id, batch_id) DO UPDATE
                   SET distinct_events = EXCLUDED.distinct_events,
                       inserted_events = GREATEST(
                         market_price_stream_batches.inserted_events,
                         EXCLUDED.inserted_events),
                       finished_at = CURRENT_TIMESTAMP""",
                (job_id, batch_id, total, inserted),
            )
            cursor.execute(
                """DELETE FROM public.market_price_stream_stage
                   WHERE job_id = %s AND batch_id = %s""",
                (job_id, batch_id),
            )
            return total, inserted
