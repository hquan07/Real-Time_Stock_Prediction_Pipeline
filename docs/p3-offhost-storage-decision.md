# P3 off-host evidence storage decision

**Superseded for the current local research scope on 2026-12-07.** The owner
chose a [same-host directory backup](p3-local-backup.md) and explicitly said
off-host storage is not needed. The options below remain historical context
if the scope later expands to machine-loss recovery; they are not a current
P3/P5 gate.

Status checked 2026-12-07: **no off-host backup destination is available**.
The owner confirmed there is no second server/NAS and no external S3 account.
No bucket, endpoint, access policy or credential has been configured. The
portable local bundle and mocked S3 round-trip test are engineering evidence;
they do not satisfy the off-host disaster-recovery gate.

## Decision boundary

The preferred S3-compatible MinIO destination needs a separate host and a
trusted HTTPS endpoint. The upstream community [MinIO repository](https://github.com/minio/minio)
was archived on 2026-04-25, so a new self-hosted community deployment also
needs an explicit maintenance/support decision. Do not attach the existing
same-host MinIO used by other projects or claim a local container as off-host
recovery. The current engineering recommendation is to use an independently
hosted, supported S3 service once one is available. This is a recommendation,
not an owner-approved provider purchase.

The backup code supports either destination: pass `--endpoint https://...`
for MinIO or another S3-compatible service, or omit `--endpoint` for AWS S3.
The [official AWS CLI v2 container and installation guidance](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-docker.html)
provides the client runtime choices. No AWS CLI is installed on this host yet;
the selected runtime must be installed or provisioned before the first real
transfer. Credential values belong only in a local secret store or a scoped
runtime identity, never in Git, CLI arguments or reports.

## Exact activation checklist

1. Name the external provider or remote host, HTTPS endpoint if applicable,
   bucket, region if applicable, and key prefix such as `p3/evidence`.
2. Create a dedicated principal limited to this bucket/prefix for upload,
   metadata check and download. Keep deletion outside the backup job. Decide
   bucket versioning, retention and capacity alarms with the storage owner.
3. Provision AWS CLI v2 and credentials locally through a secret file or
   workload identity. Confirm network/TLS trust without disabling certificate
   checks. Do not paste credentials into the repository or chat.
4. Run `scripts/p3_backup_cycle.py` once. A successful receipt must contain
   `off_host_restore_verified`, object key, SHA-256 hashes, file count and
   latest complete session. Verify the downloaded object and disposable
   restore on a separate machine before calling the DR gate complete.
5. Run the idempotent cycle hourly after EOD, alert if the latest complete
   session lacks a successful receipt, and periodically repeat a restore drill.

The current `scripts/p3_backup_cycle.py` performs steps 4 and idempotent
receipt creation once a destination and client are available. Remote
provisioning, scheduling and off-host restore evidence remain open.
