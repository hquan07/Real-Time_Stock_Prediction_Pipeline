# Same-host backup retention and capacity — 2026-12-09

Research operating defaults, pending owner pilot sign-off. The owner selected
same-host local backup only. These controls detect capacity and aged copies;
they do not recover from machine or storage-device loss.

| Backup | Minimum preservation and review point |
| --- | --- |
| PostgreSQL verified dumps | Keep at least 30 days. Once a dump exceeds 30 days, raise `database_backup_retention_review_due`. Review the latest successful restore receipt, table fingerprints and dependent P2/P3/P4 evidence before any manual deletion. |
| P3 create-only evidence bundles | Keep through P3–P5 acceptance and at least 180 days. Once a bundle exceeds 180 days, raise `p3_backup_retention_review_due`; review its manifest, receipt and phase hold before any manual deletion. |
| P2 coordinated recovery bundles | Keep through P3–P5 acceptance and at least 180 days. Raise `p2_backup_retention_review_due` for manual review after 180 days; verify a newer restore and the source offset boundary before any deletion. |

`p5-backup-capacity` checks both local directories hourly and writes an atomic
status file. It alerts if either filesystem has less than **10 GiB** free or
less than **10%** free, if a directory has no backups, if an item reaches its
review age, or if the monitor becomes unavailable/stale. The P2/P5 Telegram
watchdog routes these alert transitions along with critical dashboard
operations alerts. Neither service deletes any file. On 2026-12-09 the check
found 12 DB dumps, four P3 bundles, about 150 GiB free and no alerts.
The P2 bundle monitor was added on 2026-12-10; its source topic retention is
180 days, while already expired records remain unavailable.

Run and check:

```bash
docker compose --env-file .env --profile p5-ops up -d --no-deps \
  p5-backup-capacity p5-ops-telegram
docker compose --env-file .env --profile p5-ops ps \
  p5-backup-capacity p5-ops-telegram
python3 scripts/p5_backup_capacity.py \
  --status-file backups/p5-operations/backup-capacity-status.json --check
```

The Telegram notifier reads `/api/v1/operations` with a local `ops:read`
identity and excludes the expected `model_release_pending` warning. It keeps
its own state, sends only alert transitions and a recovery after they clear,
and retries a failed send without advancing state. Bot and dashboard tokens
remain ignored local files with mode 600. A two-message P2/P5 alert/recovery
delivery drill on 2026-12-09 was acknowledged by the Telegram API; owner
receipt confirmation is tracked separately. An exact person for the
`data-engineering` and `platform-owner` on-call roles remains required before
pilot.
