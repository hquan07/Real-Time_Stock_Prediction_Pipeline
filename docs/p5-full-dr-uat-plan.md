# P5 full recovery and owner UAT plan

Status 2026-12-07: prepared procedure, **not a completed full-system DR or
UAT**. Run only on a disposable isolated project with separate ports, database
and storage. Preserve the live research and CloudVault services.

## Recovery inventory and order

| Order | Component | Verification |
| --- | --- | --- |
| 1 | Pin Git SHA, image digests, Compose config, schema migration checksums and secret names/owners. | Rebuild the same application version without copying raw credentials into a report. |
| 2 | Restore PostgreSQL dump from a separate host into a new database. | Match table counts/fingerprints and migration checksums with the backup receipt. Measure the first successful query time. |
| 3 | Restore Kafka topic configuration/offset evidence and the matching P2 checkpoint snapshot. | No offset regression, duplicate materialization or unhandled outbox/DLQ record after restart. Do not reset the live consumer checkpoint. |
| 4 | Restore P3 immutable action/manifests from a separate-host S3-compatible store and verify SHA-256 plus Gold lineage. | Off-host download and create-only restore receipt pass; missing timely sessions remain missing. |
| 5 | Restore the model artifact and registry together, then identities/secrets via the local secret owner. | Exact artifact hash/version, valid scope/expiry, revoked token still rejected, blocked model state preserved until P3/P4 release. |
| 6 | Start API/web and replay a sealed paper input in the isolated stack. | `/health/ready`, authenticated dashboard, private alerts, P4 event parity and incident recovery pass. |

Start the RPO clock at the last source write represented in **all** restored
components; use the oldest required component as the effective restore point.
Start the RTO clock at incident declaration and stop only when the isolated
system passes the authenticated smoke and reconciliation checks. Record both
times, failed attempts, operator, hashes, image SHA and incident timeline. The
current PostgreSQL-only restore drill is insufficient for either full metric.

Owner UAT on the same pinned image covers: login/revocation and cross-user
isolation; EOD source/freshness and empty/stale states; persistent alert
create/pause/trigger; model `blocked` until approved; no-signal behavior;
paper ledger/risk/override with an eligible P3/P4 release; mobile layout;
incident delivery and recovery. Record exact test account, session, result,
owner decision and independent reviewer. Pilot go/no-go remains closed until
P3/P4, real off-host restore and UAT have passed.
