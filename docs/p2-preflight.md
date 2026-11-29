# P2 preflight: EOD research handoff

Updated: 2026-11-29. Branch: `upr/p2-preflight`.

## Branch and release boundary

P1 is complete on `upr/p1-data-contract`; PR #4 passed its branch and PR CI
gates. P2's roadmap base is `main` after P1. The requested preflight branch
was created from the P1 head because PR #4 is still unmerged. The automatic
approval review rejected a direct merge to protected/default `main` without
explicit authorization. Retarget or rebase this branch after P1 is merged;
do not represent the branch as based on `main` yet.

The product remains **EOD research with YFinance**, not realtime or a pilot.
The P2 DAG and Spark work must preserve that label and the P1 quality gate.

## P2 data handoff decision

- `market_price_validated` is the downstream notification topic. P1 publishes
  it only after the complete quality run passes. Its value is the original
  Confluent-framed `market_price.v1` payload, and an outbox retry may publish
  the same `event_id` more than once.
- Gold is the authoritative accepted bar. A P2 consumer must resolve each
  validated `event_id` against `market_price_gold_bars` joined to a
  `data_quality_runs.status='passed'` row. Use Gold `as_of_time` as the earliest
  known availability, never the source bar's session label. Fail closed if a
  validated event has no matching passed Gold row; do not silently read the
  legacy `stock_prices_stream` table.
- Start the new consumer with its own consumer group, sink/version and
  checkpoint path, for example
  `/opt/spark/checkpoints/market-price-v1/<environment>`. Keep the existing
  `stock-consumer` checkpoint untouched. P2 tests must replay a full EOD
  session and restart the consumer without duplicate sink rows.
- The current Spark job still reads `stock_raw_data` and uses the old Avro
  schema and Pandas `foreachBatch`; replacing that path and its tests is P2
  implementation work. The old job must not be relabeled as a P1 consumer.

## Incomplete quality-run policy

The market-price worker checks for idle partial runs every 60 seconds. A run
with fewer processed records than `expected_records` and no activity for
`MARKET_PRICE_RUN_TIMEOUT_SECONDS` (default 3600) becomes `failed` with reason
`incomplete_timeout`. It cannot publish to Gold. A late record for a finalized
run is retained in Bronze and routed to quarantine/DLQ with `run_finalized`;
its Kafka offset can then be committed. Replays use a new run ID. The timeout
is an idle timeout, so a continuing backfill extends its activity timestamp.

Operator check: query `data_quality_runs` for `status='failed'` and
`failure_reason='incomplete_timeout'`, inspect the missing count and producer
logs, then replay the audited source with a fresh run ID. Do not edit the
original run's status or delete its Bronze rows. An outbox backlog should be
investigated separately. The CI drill injects a partial run, advances its
activity timestamp in an isolated database, verifies timeout/DLQ, and proves
a clean replay can promote the retained valid Silver bar.

```sql
SELECT run_id, expected_records - processed_records AS missing_records,
       last_activity_at, finished_at
FROM public.data_quality_runs
WHERE status = 'failed' AND failure_reason = 'incomplete_timeout'
ORDER BY finished_at DESC;
```

Local validation applied migration `0004` after an ignored project-only dump
at `backups/p2-preflight-stockdb-20261129.dump`. The guarded disposable DB
drill passed timeout, delayed-record DLQ and clean replay. The rebuilt worker
joined all three raw-topic partitions; existing local quality runs remained
seven passed and one failed, with zero unsent outbox rows.

## Airflow activation boundary

The two legacy DAGs are manual-only (`schedule=None`). They must not be
reactivated on their old cron schedules when Airflow is started. P2 will add
separate ingestion/backfill, quality, materialization and later model/signal
DAGs with XNYS-session timing, `logical_date`/`run_id`/`data_cutoff`, retry
rules and rerun tests. Airflow was not running in the local project stack at
this preflight review; DAG runtime import and schedule drills belong to P2.
