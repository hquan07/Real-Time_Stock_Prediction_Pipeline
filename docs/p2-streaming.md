# P2 validated Gold stream and EOD orchestration

Updated: 2026-12-02. Branch: `upr/p2-streaming`, based on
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
   `docker compose --env-file .env --profile p2 up -d --build market-price-spark`.
   The Compose job is a local development deployment using `local[2]`.
   The Spark image now packages the validated Gold job and its Python package.
   It does not read its source from the active checkout at runtime, so a
   branch switch cannot hide the job file while the container is running.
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

## EOD Airflow contract

`eod_research_ingestion` runs at 01:00 UTC Tuesday–Saturday. This is 20:00
New York time in winter and 21:00 in summer, after the XNYS close plus the
three-hour P1 freshness grace, including early closes. `select_session`
maps the interval end to the prior New York date and skips exchange holidays.
Both new DAGs are paused upon creation; enable the scheduled DAG only after
the P1 worker, Spark job and monitor are running. `eod_research_backfill` is
manual and requires `dag_run.conf.session_date` in `YYYY-MM-DD` form. A
backfill cannot target a non-session or an unfinished session. Both DAGs use
the same `select_session → publish_eod → check_quality →
check_materialization` gates. Historical fetch uses exact start/end dates and
publishes a new run ID; quality and sink retain the source and availability
timestamps. A fully approved session is a no-publish rerun. The legacy model
training and signal DAGs remain manual pending P3/P4 review.

The DAG passes `logical_date`, Airflow run ID, session date, data cutoff and
provider run ID in task metadata. Quality waits for a passed complete run;
materialization waits for all configured YFinance symbols in the Gold-gated
sink. Both time out after ten minutes. If a provider publish is partial, wait
for the P1 incomplete-run timeout and replay the audited session with a new
run ID; do not edit the failed run or promote partial Gold.

Airflow 2.9.3 constraints required pandas 2.1.4, loguru 0.7.2 and requests
2.31.0 in its separate image. The Airflow log mount is now a project volume
because the previous host `logs/` directory was not writable by the Airflow
UID. Existing host logs were preserved.

## Monitoring and incident response

Start `market-price-monitor` with the P2 profile after the Spark job. Its
JSON snapshot and Compose health check report committed Kafka lag, last batch
duration, stage backlog/age, pending DLQ outbox rows, checkpoint age and
YFinance session freshness. The checkpoint reader ignores an uncommitted
offset file. Default local alert thresholds are 1,000 lagged records, 900
seconds of checkpoint age *when lag exists*, 120 seconds of staged rows and
60 seconds for a completed batch. `eod_session_stale` compares the sink with
the latest completed XNYS session. Tune these thresholds only with a recorded
research SLA; the monitor has no external paging integration yet.

| Symptom | Owner and priority | First action |
| --- | --- | --- |
| `consumer_lag`, `checkpoint_stalled`, unhealthy Spark | Data engineer, P1 | Check Spark logs and committed offsets; preserve checkpoint and stage rows. |
| `stage_batch_stalled`, `batch_slow` | Data engineer, P1 | Check `market_price_stream_stage`, Gold join, passed quality run and batch logs. Resolve missing/failed Gold before restarting Spark. |
| `dlq_pending` or failed quality run | Data engineer, P1 | Inspect quarantine reason and outbox delivery; replay with a new run ID after source correction. |
| `eod_session_stale` or Airflow task timeout | Data engineer, P1 after the freshness grace | Verify XNYS session, YFinance response, P1 worker, quality run and materialization; rerun the exact session. |
| Database or checkpoint loss | Platform owner, P1 | Preserve incident evidence, restore verified project backup and matching checkpoint snapshot in an isolated environment first. |

Read-only checks:

```bash
docker compose --env-file .env --profile p2 ps market-price-spark market-price-monitor
docker compose --env-file .env --profile p2 logs --tail=100 market-price-spark market-price-monitor
docker compose --env-file .env --profile p2 exec -T market-price-monitor \
  python -m stock_pipeline.streaming.ops.monitor --once --fail-on-alert
```

For a stuck stage, inspect its `job_id`, `batch_id`, `event_id`, and age;
compare with `market_price_gold_bars` and `data_quality_runs`. A stage row
cannot be discarded merely to make health green. If the failure is an unknown
schema ID, stop publication and review a consumer/schema migration. For DLQ,
read `market_price_quarantine` and failed quality results, correct the source,
then use the existing audited CSV replay or the manual EOD backfill DAG.

## Local P2 acceptance evidence, 2026-11-29

- The Airflow image parsed both new DAGs and both legacy manual DAGs with zero
  import errors. `airflow dags test` in disposable SQLite metadata skipped the
  Thanksgiving holiday run, then succeeded on all four tasks for the November
  27 session. The manual backfill DAG also succeeded for the same explicit
  session. Three direct task reruns all returned `already_approved` and
  published zero new bars. A live scheduler was subsequently activated on
  2026-12-06 as recorded below.
- A fixture CSV for January 3, 2024 published ten symbols through Kafka and
  the P1 worker. The first quality run passed with nine accepted and one
  existing duplicate; Spark inserted nine rows. Two more full-session replays
  each passed with ten duplicates. The sink held ten distinct event IDs for
  that session. From first publish at 12:38:32 UTC to the Spark batch commit
  at 12:39:07 UTC was 35 seconds; the Spark batch itself took about 7 seconds.
  This is one local ten-symbol measurement, not a sustained throughput claim.
- The monitor was healthy after replay: lag 0, 32 validated events processed,
  31 unique rows inserted overall, stage 0, pending DLQ 0 and no alerts. A
  forced zero-millisecond batch threshold emitted `batch_slow` and exit 1.
- A project PostgreSQL dump restored into a uniquely named disposable
  database in about one second; 22 of 22 snapshot sink rows joined passed
  Gold with matching `as_of_time`. The test database was removed. A checkpoint
  archive was extracted into `/tmp` and its `metadata`, committed batch and
  offset files verified. These two snapshots preceded the ten-symbol replay;
  they are ignored local artifacts under `backups/`.

The restore drill verifies artifact readability and database lineage. It did
not replace the live checkpoint or run a second Spark consumer from the
restored pair. Pilot RPO/RTO, automated backup cadence, external alert
delivery and managed Spark operation remain P5 release work. P2 is ready for
code review as an EOD research implementation, not a pilot release.

## Scheduler activation on 2026-12-06

The project database was dumped before Airflow metadata initialization.
The scheduler runs from this P2 checkout with its persistent log volume.
Only `eod_research_ingestion` is unpaused. Both legacy DAGs and the manual
backfill DAG remain paused. A scheduler heartbeat health check is configured.

Airflow created `scheduled__2026-12-04T01:00:00+00:00` without a manual trigger.
It ran from 05:56:03 to 05:56:09 UTC on 2026-12-06, with all four tasks
successful. Its interval ends at 01:00 UTC on 2026-12-05, targeting the
2026-12-04 EOD session. The task found the ten-symbol Gold session already
approved and published zero additional rows, then verified quality and
materialization. This proves scheduler execution and idempotent reruns.
The next normal schedule is 2026-12-08 01:00 UTC for the 2026-12-07 session.
Fresh provider delivery on that future run still requires observation.

The P3 collector has an explicit `--evidence-only` deployment mode.
Airflow owns EOD publication, while the collector waits for passed Gold,
captures corporate actions, and freezes the daily manifest. Its retry loop
handles the delay between the scheduled task and completed Gold.
Keep the P2 and P3 checkouts while their services mount the source. Preserve
the project database dump, checkpoint and ignored P3 evidence before moving
the deployment to an integrated checkout.
