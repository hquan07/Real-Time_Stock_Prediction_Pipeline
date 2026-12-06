"""P2 local stream health: Kafka lag, checkpoint, batch and DLQ evidence."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from kafka import KafkaConsumer, TopicPartition
import psycopg2

from stock_pipeline.config.settings import DatabaseSettings, KafkaSettings
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session


TOPIC = "market_price_validated"


def committed_checkpoint(path: Path) -> tuple[int | None, dict[int, int], int | None, int | None]:
    """Read the last committed Spark offsets, not an uncommitted offset file."""
    commits = path / "commits"
    batch_ids = [int(item.name) for item in commits.iterdir() if item.name.isdecimal()] if commits.exists() else []
    if not batch_ids:
        return None, {}, None, None
    batch_id = max(batch_ids)
    offset_file = path / "offsets" / str(batch_id)
    lines = offset_file.read_text().splitlines()
    if len(lines) < 3 or lines[0] != "v1":
        raise ValueError(f"Invalid Spark offset log for committed batch {batch_id}")
    metadata = json.loads(lines[1])
    source_offsets = json.loads(lines[2]).get(TOPIC, {})
    committed = {int(partition): int(offset) for partition, offset in source_offsets.items()}
    age = max(0, int(time.time() - (commits / str(batch_id)).stat().st_mtime))
    return batch_id, committed, age, int(metadata["batchTimestampMs"])


def snapshot() -> dict:
    environment = os.getenv("PIPELINE_ENV", "dev")
    job_id = f"market-price-v1-{environment}"
    checkpoint = Path(os.getenv(
        "P2_CHECKPOINT_DIR", f"/checkpoints/market-price-v1/{environment}",
    ))
    batch_id, committed, checkpoint_age, batch_started_ms = committed_checkpoint(checkpoint)

    kafka = KafkaSettings.from_env()
    with closing(KafkaConsumer(bootstrap_servers=kafka.bootstrap_servers,
                               enable_auto_commit=False)) as consumer:
        partitions = consumer.partitions_for_topic(TOPIC)
        if not partitions:
            raise RuntimeError(f"Kafka topic {TOPIC} is unavailable")
        topic_partitions = [TopicPartition(TOPIC, partition) for partition in sorted(partitions)]
        end_offsets = consumer.end_offsets(topic_partitions)
    lag = sum(max(0, end_offsets[tp] - committed.get(tp.partition, 0)) for tp in topic_partitions)
    regressed = any(end_offsets[tp] < committed.get(tp.partition, 0) for tp in topic_partitions)

    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT coalesce(sum(distinct_events), 0),
                          coalesce(sum(inserted_events), 0)
                   FROM public.market_price_stream_batches WHERE job_id = %s""",
                (job_id,),
            )
            processed, inserted = cursor.fetchone()
            cursor.execute(
                """SELECT count(*), EXTRACT(EPOCH FROM
                          (CURRENT_TIMESTAMP - min(staged_at)))
                   FROM public.market_price_stream_stage WHERE job_id = %s""",
                (job_id,),
            )
            stage_rows, oldest_stage_age = cursor.fetchone()
            cursor.execute(
                """SELECT count(*), count(*) FILTER (WHERE sent_at IS NULL)
                   FROM public.market_price_outbox
                   WHERE topic = 'market_price_dlq'"""
            )
            dlq_total, dlq_pending = cursor.fetchone()
            cursor.execute(
                """SELECT max((event_time_utc AT TIME ZONE 'America/New_York')::date)
                   FROM public.market_price_stream_bars WHERE source = 'yfinance'"""
            )
            latest_session = cursor.fetchone()[0]
            finished_at = None
            if batch_id is not None:
                cursor.execute(
                    """SELECT finished_at FROM public.market_price_stream_batches
                       WHERE job_id = %s AND batch_id = %s""",
                    (job_id, batch_id),
                )
                row = cursor.fetchone()
                finished_at = row[0] if row else None

    expected = expected_eod_session(datetime.now(timezone.utc))
    batch_duration_ms = (max(0, int(finished_at.timestamp() * 1000) - batch_started_ms)
                         if finished_at and batch_started_ms is not None else None)
    alerts = []
    max_lag = int(os.getenv("P2_MAX_LAG_RECORDS", "1000"))
    max_age = int(os.getenv("P2_MAX_CHECKPOINT_AGE_SECONDS", "900"))
    max_stage_age = int(os.getenv("P2_MAX_STAGE_AGE_SECONDS", "120"))
    max_batch_ms = int(os.getenv("P2_MAX_BATCH_DURATION_MS", "60000"))
    if lag > max_lag:
        alerts.append("consumer_lag")
    if lag and (checkpoint_age is None or checkpoint_age > max_age):
        alerts.append("checkpoint_stalled")
    if regressed:
        alerts.append("kafka_offset_regressed")
    if dlq_pending:
        alerts.append("dlq_pending")
    if oldest_stage_age is not None and oldest_stage_age > max_stage_age:
        alerts.append("stage_batch_stalled")
    if batch_duration_ms is not None and batch_duration_ms > max_batch_ms:
        alerts.append("batch_slow")
    if latest_session is None or latest_session < expected:
        alerts.append("eod_session_stale")
    return {
        "job_id": job_id, "topic": TOPIC, "committed_batch_id": batch_id,
        "lag_records": lag, "checkpoint_age_seconds": checkpoint_age,
        "processed_events_total": int(processed),
        "inserted_events_total": int(inserted),
        "last_batch_duration_ms": batch_duration_ms,
        "stage_pending_rows": stage_rows,
        "oldest_stage_age_seconds": int(oldest_stage_age) if oldest_stage_age is not None else None,
        "dlq_total": dlq_total, "dlq_pending": dlq_pending,
        "latest_yfinance_session": latest_session.isoformat() if latest_session else None,
        "expected_yfinance_session": expected.isoformat(), "alerts": alerts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            result = snapshot()
            print(json.dumps(result, sort_keys=True), flush=True)
            if args.once:
                if args.fail_on_alert and result["alerts"]:
                    raise SystemExit(1)
                return
        except Exception:
            if args.once:
                raise
            import logging
            logging.exception("P2 monitor collection failed")
        time.sleep(60)


if __name__ == "__main__":
    main()
