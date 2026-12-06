"""Verify passed-Gold joins, replay idempotency and fail-closed behavior."""

from __future__ import annotations

import os

import psycopg2

from stock_pipeline.config.settings import DatabaseSettings
from stock_pipeline.streaming.jobs.market_price_materialize import finalize_stage_batch


def main() -> None:
    settings = DatabaseSettings.from_env()
    if (settings.database == "stockdb" or not os.getenv("P1_TEST_DATABASE")
            or settings.database != os.environ["P1_TEST_DATABASE"]):
        raise RuntimeError("Refusing P2 materialization drill outside the disposable database")
    job_id = "p2-ci-gold"
    with psycopg2.connect(**settings.connect_kwargs()) as connection:
        with connection.cursor() as cursor:
            cursor.execute("""SELECT event_id FROM public.market_price_gold_bars
                              WHERE source = 'yfinance' AND quality_run_id = 'p1-test-good'
                              ORDER BY event_time_utc LIMIT 1""")
            approved = cursor.fetchone()[0]
            cursor.execute("""SELECT event_id FROM public.market_price_silver
                              WHERE quality_run_id = 'p1-test-gap' LIMIT 1""")
            failed_run_event = cursor.fetchone()[0]
            cursor.execute("""INSERT INTO public.market_price_stream_stage
                              (job_id, batch_id, event_id, kafka_partition,
                               kafka_offset, schema_id)
                              VALUES (%s, 0, %s, 0, 1, 1),
                                     (%s, 0, %s, 0, 2, 1)""",
                           (job_id, approved, job_id, approved))
    assert finalize_stage_batch(job_id, 0) == (1, 1)
    with psycopg2.connect(**settings.connect_kwargs()) as connection:
        with connection.cursor() as cursor:
            cursor.execute("""SELECT count(*), bool_and(s.as_of_time = g.as_of_time),
                                     bool_and(s.quality_run_id = g.quality_run_id)
                              FROM public.market_price_stream_bars s
                              JOIN public.market_price_gold_bars g USING (event_id)""")
            assert cursor.fetchone() == (1, True, True)
            cursor.execute("""INSERT INTO public.market_price_stream_stage
                              (job_id, batch_id, event_id, kafka_partition,
                               kafka_offset, schema_id)
                              VALUES (%s, 1, %s, 0, 3, 1),
                                     (%s, 2, %s, 0, 4, 1),
                                     (%s, 3, %s, 0, 5, 1)""",
                           (job_id, approved, job_id, "f" * 64, job_id, failed_run_event))
    assert finalize_stage_batch(job_id, 1) == (1, 0)
    for batch_id in (2, 3):
        try:
            finalize_stage_batch(job_id, batch_id)
        except RuntimeError as error:
            assert "passed Gold bars" in str(error)
        else:
            raise AssertionError("Unknown or failed-run event passed the Gold gate")
    with psycopg2.connect(**settings.connect_kwargs()) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM public.market_price_stream_bars")
            assert cursor.fetchone() == (1,)
            cursor.execute("""SELECT count(*) FROM public.market_price_stream_stage
                              WHERE job_id = %s AND batch_id IN (2, 3)""", (job_id,))
            assert cursor.fetchone() == (2,)
    print("P2 materialization drill passed: Gold provenance, replay and fail-closed gate")


if __name__ == "__main__":
    main()
