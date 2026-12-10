# P2 coordinated same-host backup and restore — 2026-12-10

**Result:** a repeatable 12-hour backup service is running and an isolated
restore/replay from a produced bundle passed. This is component recovery for
local research, not a host-loss recovery plan or a pilot RPO/RTO agreement.

## Capture rule

`p2-coordinated-backup` reads the committed Spark checkpoint, Kafka partition
bounds and P2 PostgreSQL batch/stage/DLQ state. It proceeds only when the
checkpoint batch equals the database's latest batch, the checkpoint offsets
equal Kafka end offsets, and stage and pending DLQ are empty. It then makes a
new PostgreSQL exported-snapshot dump, restores it into a disposable database
for fingerprint verification, copies the checkpoint, exports the retained
Kafka records and pins the checked-in Avro v1 Schema Registry identity. The
source is checked again before the create-only bundle is published. Any source
movement fails the cycle; failure is written to an atomic status file and the
service retries after five minutes. A successful cycle repeats after 12 hours.

The validated topic's retention was raised from 7 to **180 days** on this host
and in Compose for newly created topics. The old seven-day policy had already
removed some records. A bundle records the source's true beginning offsets;
restore adds marked padding **only in an empty isolated broker** so the copied
checkpoint and retained records retain their exact offsets. It cannot replay
market events removed before the backup. A checkpoint behind Kafka's retained
beginning is rejected. The backup stays on the same machine and cannot cover
machine or storage-device loss.

The backup directory is `backups/p2-recovery` (ignored by Git). The service
mounts the live checkpoint read-only and publishes only after checking all
bundle file hashes. `--check` re-reads the latest bundle and status;
`p5-backup-capacity` reviews its disk space and 180-day age, while
`p5-ops-telegram` routes `p2_backup_unverified` and capacity alerts. No job
deletes old bundles automatically.

## Observed bundle and isolated recovery

The bundle `20261210T105047-2528bb15be35577d` has manifest SHA-256
`2528bb15be35577d50d1c8b2b63c080d28569d3eea19fbce305d438b08cfd953`.
The database dump SHA-256 is
`e97e862f07533f8ea428aa331a46054cba052c63bae9205df01c9c3130efc724`;
its 2026-12-10 10:50:46 UTC snapshot restored and matched fingerprints for
73 public tables. The checkpoint had 60 files at batch 13, Kafka end offsets
1049/262/1310 and beginning offsets 1025/256/1280. The 60 retained Kafka
records had SHA-256
`a48ccd61efdab06a6cba3f1f9d6346e0b7aa51dfd0ddb86ce69aeeec580106b8`.
Schema Registry v1 was ID 1.

The disposable `stock-p2-cycle-drill` project had no host ports or live
volumes. It restored the bundle dump into a new `p5_test` database, rebuilt
the empty Kafka topic with offset padding, read back all retained Kafka bytes
and registered Avro v1 as ID 1. Spark resumed from the copied checkpoint. One
existing retained event was appended only to that broker at partition 0,
offset 1049. Batch 14 completed with one distinct event and **zero inserted
events**; the sink stayed at 2,620 rows, stage stayed empty, and checkpoint
offsets advanced to 1050/262/1310. The first disposable container started at
10:51:40 UTC and batch 14 finished at 10:53:34 UTC, about 114 seconds to
replay commit. This interval excludes preparation and final reconciliation,
so it is not a full incident RTO. The disposable project and `/tmp` copy were
removed after verification. CloudVault and the live P2 components were not
stopped; the validated topic's retention change was the only live P2
configuration change.

## Operation and remaining gates

```bash
mkdir -p backups/p2-recovery
docker compose --env-file .env --profile p2-backup build p2-coordinated-backup
docker compose --env-file .env --profile p2-backup up -d --no-deps p2-coordinated-backup
docker compose --env-file .env --profile p2-backup ps p2-coordinated-backup
docker compose --env-file .env --profile p2-backup run --rm --no-deps \
  p2-coordinated-backup --destination /out --check
```

For a restore drill, use the isolated
[`infrastructure/compose/p2-recovery-test.yml`](../infrastructure/compose/p2-recovery-test.yml)
project with a new project name and temporary directory. Restore the pinned
dump into its `p5_test` database, import the bundle's `topic` directory using
`scripts/p2_recovery_topic.py restore`, register the pinned Avro v1 schema,
copy its `checkpoint` directory, and start Spark. Verify `topic verify`, the
latest batch, stage count and sink count before cleaning only that disposable
project. Never reset the live checkpoint or import padding to the live broker.

The next full-system drill still needs synchronized model/registry artifacts,
the approved P4 paper ledger, owner UAT and independently accepted RPO/RTO.
