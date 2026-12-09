# P5 component recovery drill — 2026-12-08

**Result: scoped drill passed; full P5 recovery and UAT remain open.** This was
a same-host local research rehearsal. It does not demonstrate recovery from
machine or storage-device loss, a synchronized Kafka replay, a releasable P3
model, or the P4 paper ledger.

## Isolation and provenance

- The drill used only the new Compose project `stock-p5-release-drill` and a
  mode-700 disposable directory under `/tmp`. Its PostgreSQL and Redis had no
  host ports; web used a random loopback port. The existing research project
  and CloudVault were not stopped or reconfigured. The temporary project,
  containers and files were removed after verification.
- The tested source was based on Git `c454629b6bcfab0c32c9bc3dfd5535c9db33af37`;
  the P3 backup cadence and P5 startup-retry changes were then committed as
  `489b2564411eeeaf9440f3b3f3e80c73c226dc30`. The isolated Compose file
  SHA-256 was `e6b7253fbe16e36cb824eb99556f68aa0f2ca2c960aac53165e781abfd34cc90`.
- Images used: API `sha256:c7abe4bdb84b7debdd57420c748a146efc7ace086434c65abe1c0dc99f928dc1`,
  web `sha256:88a10168f2425abaaf6eb0dceabd52428b1e9ba59ad9c865a02794f62185f8d2`,
  updated P5 backup scheduler `sha256:437d348c259be559f341d5ef5d411d20019abc10bbdecf8c72a9d1d0fc4550c8`.
  The local test identities were generated only for the disposable project;
  no token or database password is recorded here.

## Verified components

| Component | Observation |
| --- | --- |
| PostgreSQL | The live backup/restore check produced an exported-snapshot dump at `2026-12-08T02:40:32Z`, SHA-256 `b48820dee75f2fb18e80765f32e4ee4bab30857c6e532af1c57eca4c94f621b6`. The dump was copied into a new `p5_test` PostgreSQL container, verified again, and restored with `pg_restore --exit-on-error`. Fingerprints for all 73 public tables and checksums for all six migration files matched the source receipt. The 73 fingerprints still matched after the dependency failure drill. |
| P3 evidence | The current same-host bundle `2026-12-07-debbd78d029f699e` contained six frozen files through the 2026-12-07 session. Manifest SHA-256 `a1dfe56bbc426f0acacc6d1d01c565b93e1502ba0a68618020b4d2f9d2a58158` and its create-only receipt were checked; the bundle was restored into a disposable directory. The collector then reported 2/30 contiguous Gold and action sessions. |
| P2 checkpoint files | A read-only copy of `/checkpoints/market-price-v1/dev` from the live monitor was checked against source hashes before and after copying, then restored to another disposable directory. All 52 file hashes matched; inventory SHA-256 `94e20fec73541bb4652c13bf4d37db3800c603381e454ac12b75ee591d4b7b13`. This is a file restore, not a Kafka replay or offset-consistency result. |
| API and web | Both were healthy on the restored database. The web returned HTTP 200. `/health/ready`, authenticated session and operations passed; anonymous session returned 401; model prediction remained `blocked`. |
| Failure and recovery | The guarded P5 drill passed token revocation, rate limiting, Redis/PostgreSQL stop and recovery, and lag/backup/stale/API alert checks. Only containers in the disposable Compose project were stopped. |

The scheduler initially wrote `restore_verified=false` at `02:20Z` after the
services restarted. A one-off backup/restore succeeded at `02:40Z` (73
tables, 0.863 seconds for its DB restore), so the failure was transient. The
scheduler now retries failures after five minutes instead of waiting its full
12-hour successful-cycle interval. Its first run after replacement succeeded
at `02:48Z` (73 tables, 1.077 seconds for its DB restore). The P3 same-host
backup interval was shortened from one hour to five minutes after the new
Gold/action pair exposed a copy lag; the service was healthy after replacement.

## Still required before P5 recovery acceptance

1. The matching Kafka/checkpoint/DB resume passed in a later
   [isolated P2 drill](p2-kafka-checkpoint-recovery-20261209.md). Turn that
   one-off snapshot into a repeatable monitored backup, then include it in
   the final synchronized P5 recovery run.
2. When P3 has an eligible version, restore the exact model artifact and
   registry state together, then exercise an approved P4 sealed paper replay.
   Existing model reports are not a releasable model bundle.
3. Restore owner-managed identities/secrets into the isolated target, verify
   revocation and run owner UAT with an independent reviewer. This drill used
   disposable identities only.
4. Time a complete multi-component incident from declaration through the last
   reconciled healthy check. The DB-only restore timings above are **not**
   end-to-end RTO; no synchronized multi-component restore point or measured
   RPO was established. Record the same-host host-loss exclusion in the owner
   decision and set retention/disk-capacity policy.
