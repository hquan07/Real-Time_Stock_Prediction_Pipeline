# P5 local recovery and owner UAT plan

Status 2026-12-07: prepared procedure, **not a completed recovery drill or
UAT**. The owner selected same-host backups for local research; host or storage
device loss is outside this scope. Run only on a disposable isolated project
with separate ports, database and storage. Preserve the live research and
CloudVault services.

A [scoped component drill on 2026-12-08](p5-component-recovery-drill-20261208.md)
restored PostgreSQL and P3 evidence, copied and checked P2 checkpoint files,
and exercised the private API and dependency recovery. A later
[isolated Kafka/checkpoint drill](p2-kafka-checkpoint-recovery-20261209.md)
resumed Spark without duplicate sink materialization. Model/registry restore,
paper replay, owner UAT and full-system
RPO/RTO remain open.

A [12-hour P2 backup cycle and isolated restore on 2026-12-10](p2-coordinated-backup-20261210.md)
now automate the quiet-point Kafka/checkpoint/PostgreSQL bundle. The bundle
retains the source's Kafka retention boundary, so records already expired
before capture cannot be replayed. Model/registry and P4 paper state are
still outside this P2 component bundle.

## Recovery inventory and order

| Order | Component | Verification |
| --- | --- | --- |
| 1 | Pin Git SHA, image digests, Compose config, schema migration checksums and secret names/owners. | Rebuild the same application version without copying raw credentials into a report. |
| 2 | Restore PostgreSQL dump from the selected local backup directory into a new database. | Match table counts/fingerprints and migration checksums with the backup receipt. Measure the first successful query time. |
| 3 | Restore Kafka topic configuration/offset evidence and the matching P2 checkpoint snapshot. | No offset regression, duplicate materialization or unhandled outbox/DLQ record after restart. Do not reset the live consumer checkpoint. |
| 4 | Restore P3 immutable action/manifests from the separate same-host directory and verify SHA-256 plus Gold lineage. | Create-only bundle and local restore receipt pass; missing timely sessions remain missing. |
| 5 | Restore the model artifact and registry together, then identities/secrets via the local secret owner. | Exact artifact hash/version, valid scope/expiry, revoked token still rejected, blocked model state preserved until P3/P4 release. |
| 6 | Start API/web and replay a sealed paper input in the isolated stack. | `/health/ready`, authenticated dashboard, private alerts, P4 event parity and incident recovery pass. |

Start the RPO clock at the last source write represented in **all** restored
components; use the oldest required component as the effective restore point.
Start the RTO clock at incident declaration and stop only when the isolated
system passes the authenticated smoke and reconciliation checks. Record both
times, failed attempts, operator, hashes, image SHA and incident timeline. The
isolated Kafka/checkpoint drill measured 213.3 seconds for its bounded replay,
but it is not a full-system incident RTO. No same-host copy can support a
host-loss RPO/RTO claim.

Owner UAT on the same pinned image covers: login/revocation and cross-user
isolation; EOD source/freshness and empty/stale states; persistent alert
create/pause/trigger; model `blocked` until approved; no-signal behavior;
paper ledger/risk/override with an eligible P3/P4 release; mobile layout;
incident delivery and recovery. Record exact test account, session, result,
owner decision and independent reviewer. Pilot go/no-go remains closed until
P3/P4, component-level recovery and UAT have passed, with the host-loss
exclusion recorded in the owner go/no-go decision.
