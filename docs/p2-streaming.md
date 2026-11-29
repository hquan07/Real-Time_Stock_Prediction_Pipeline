# P2 validated Gold stream: first implementation slice

Updated: 2026-11-29. Branch: `upr/p2-streaming`, based on
`upr/p2-preflight` while PR #5 remains open. The product is still **EOD
research**; this service does not make the feed realtime or enable signals.

## Data flow and guarantees

`market_price_validated` is a notification after a P1 quality run passes.
The new `market-price-spark` service reads its fixed Avro v1 schema ID and
Confluent wire body, then stages `event_id` and Kafka coordinates by stable
job/batch ID using Spark JDBC. A PostgreSQL transaction checks every distinct
event against `market_price_gold_bars` and a passed quality run. It copies the
approved Gold bar, including `as_of_time`, into
`market_price_stream_bars` and removes that batch's stage rows. Missing or
unapproved Gold fails the batch and leaves stage evidence for inspection.

Kafka/outbox delivery is at least once. The sink's `event_id` primary key and
batch stage deduplication make retry and checkpoint recovery idempotent.
`market_price_stream_batches` records distinct and newly inserted counts.
The sink preserves `source`; local `fixture` bars can be inspected there,
while research consumers must continue filtering for YFinance Gold. The
legacy `spark-consumer` still reads `stock_raw_data` with its old checkpoint;
the P2 job uses a separate
`/opt/spark/checkpoints/market-price-v1/<environment>` directory in the
persistent checkpoint volume. A new schema version requires a reviewed
consumer update; v1 rejects other Registry IDs.

## Local operation

1. Keep a project PostgreSQL backup, then apply migration `0005` with
   `python scripts/migrate.py up` in an environment that can reach PostgreSQL.
2. Start Kafka, PostgreSQL and Schema Registry, then run
   `docker compose --env-file .env --profile p2 up -d market-price-spark`.
   The Compose job is a local development deployment using `local[2]`.
3. Check `market_price_stream_batches`, `market_price_stream_stage`,
   `market_price_stream_bars`, the job logs and checkpoint directory. A
   nonempty stage after failure is diagnostic evidence; resolve the missing
   Gold/contract problem before restarting. Do not delete the checkpoint to
   clear an error.
4. For a recovery drill, stop or kill only `market-price-spark`, then start
   it again with the same volume and job ID. Compare sink count, batch log and
   committed offsets before and after.

The local project database was backed up to ignored
`backups/p2-streaming-stockdb-20261129.dump` before applying `0005`.
Schema Registry returned v1 ID 1. The first local P2 batch materialized 22
passed Gold bars (11 YFinance, 11 fixture) for ten distinct symbols; stage
count became zero. Replaying one approved Kafka event created a second batch
with `distinct=1, inserted=0`; sink count remained 22. After killing and
restarting only `market-price-spark`, the stream resumed at batch 2 with its
prior committed offsets and no duplicate sink row. All 22 sink rows matched
passed Gold and identical `as_of_time`. The isolated database CI drill also
tests replay and rejects unknown or failed-run events.

## Remaining P2 work

- Build separate XNYS-aware Airflow ingestion/quality/materialization DAGs;
  keep legacy training and signal DAGs manual until P3/P4 gates are met.
- Add consumer lag, batch latency/failure, DLQ and checkpoint-age monitoring;
  define alerts and a dead-batch investigation runbook.
- Measure a one-day replay under load against the research freshness target,
  and run a database/checkpoint restore drill. Compose runtime evidence alone
  does not certify a pilot RPO/RTO or a managed Spark deployment.
