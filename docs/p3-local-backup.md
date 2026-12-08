# P3 same-host evidence backup

Owner scope change on 2026-12-07: a separate off-host copy is **not required**
for the current local research workflow. This backup protects against a lost
checkout or accidental corruption of the live P3 evidence directory. It does
not survive loss of the machine or its storage device, and it is not a
full-system disaster-recovery result.

The P3 collector continues writing immutable action snapshots and daily Gold
manifests under the integration worktree's ignored `backups/` directory.
`p3-local-backup` reads that directory without write access and writes to the
separate, ignored local directory selected by `P3_LOCAL_BACKUP_DIR` in the
worktree's `.env`. On this host the destination is the existing main checkout's
`backups/p3-evidence-bundles/`. It does not mount or alter CloudVault.

Each cycle fingerprints the exact source filenames and SHA-256 values. A new
fingerprint creates a new bundle, so a later research manifest is not silently
skipped within the same XNYS session. The job verifies the bundle, restores it
to a disposable directory, and writes a create-only receipt. Repeated cycles
verify the same bundle without overwriting it. The mutable
`p3-local-backup-status.json` supports the Docker healthcheck; a missing,
stale, changed or corrupt copy makes the service unhealthy. The loop runs at
startup and every five minutes afterward. It never deletes old bundles.

```bash
docker compose --env-file .env --profile p3-local-backup up -d --no-deps p3-local-backup
docker compose --env-file .env --profile p3-local-backup ps p3-local-backup
docker exec real-time_stock_prediction_pipeline-p3-local-backup-1 \
  python /app/scripts/p3_local_backup_cycle.py --source /out --destination /backup --check
```

On 2026-12-07 a real same-host cycle copied four frozen files through
2026-12-04 to bundle `2026-12-04-c35b25b817ffbaa0`, verified the manifest
checksum and restored the bundle. The service then started and passed its
healthcheck. Its receipt and status are in the ignored destination. The
collector remained healthy. This is the accepted **same-host P3 evidence
backup** for the current research scope; PostgreSQL, P2 checkpoint, registry,
model artifacts and secrets still need their own recovery checks. Capacity,
retention and measured component-level RPO/RTO remain P5 operating decisions.

On 2026-12-08 the 2026-12-07 Gold/action pair raised the source inventory to
six files. A new create-only bundle was restored and verified. The service
interval was reduced from one hour to five minutes to shorten the window
between a newly frozen file and its verified copy.
