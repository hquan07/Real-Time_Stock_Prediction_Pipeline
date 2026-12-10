# P3–P5 integrated research baseline

Status checked on 2026-12-06. Branch `upr/p3-p5-integration` combines the
P2/P5 baseline with P3 acceptance remediation and the P4 research rehearsal.
It is an integration candidate, **not** a phase acceptance or pilot release.

## Integration decisions

- Keep the P2 worker's bounded Kafka poll and incomplete-run expiry check. Use
  P3's `drain_outbox` after startup and each processed record so a quality run
  with more than one outbox page is fully published.
- Keep both legacy Airflow DAGs unscheduled and paused on creation. Keep the
  P2 EOD DAG and add the P3 runtime checks in CI.
- Order migrations as P2 `0004`/`0005`, P4 rehearsal ledger `0006`, and P5
  private alerts `0007`. The P4 migration was previously named `0004` on its
  separate branch; no accepted environment had applied that branch migration.
- Preserve the P5 API's blocked model response. A model cannot become visible
  because code branches have been combined; the release gates still decide.
- Keep the P3 evidence collector in `--evidence-only` mode while Airflow owns
  EOD publication. Do not launch a second publisher on the shared project.

## Acceptance state and exact remaining sequence

| Phase | Current evidence | Gate still required |
| --- | --- | --- |
| P3 | Approved numerical/action policy and fail-closed registry/inference code. The latest available gate audit reports `NO_POINT_IN_TIME_WINDOW` and `NO_VERIFIED_CORPORATE_ACTION_WINDOW`; existing Ridge and Random Forest reached 0/5 folds beating the best baseline. | Collect 30 contiguous timely Gold and action observations; evaluate a candidate above the best baseline in all five verified folds; freeze and score a separate 30-target-session prospective protocol; then obtain candidate-specific holdout release and independent review. |
| P4 | Owner-approved rehearsal and research holding policy, deterministic fixture replay, risk gate and audit ledger. | Use an eligible P3 model and observed Gold/action/friction data; independently review accounting, benchmark and strategy threshold; exercise operator recovery; collect the approved 12-week sealed paper window and record go/no-go. |
| P5 | Private EOD dashboard, persistent alerts, telemetry and DB restore evidence passed local and CI checks on its source branch. | Integrate and verify approved P3/P4 model, signal and paper contracts; complete owner UAT, independent review, remaining incident delivery, component-level recovery within the owner-selected same-host scope and pilot go/no-go. |

Thirty new XNYS observations and 12 weeks of paper activity are elapsed-time
conditions. A backfill, synthetic fixture or branch merge cannot satisfy them.
The separate historical rehearsal now runs the frozen 2026-12-04 Gold snapshot
through feature generation, five-fold development evaluation and a read-only
gate audit. It produced 2,110 development feature rows, kept the holdout sealed
and correctly rejected retrospective results as verified P3 evidence. Both
current models beat the best baseline in 0/5 folds. Its create-only reports
live under ignored `backups/p3-historical-tests/`; new Gold and action evidence
continues in the P3 collector, at 1/30 contiguous sessions on
2026-12-07. See [historical rehearsal](p3-implementation.md#historical-rehearsal-while-new-sessions-accrue).
If the current model still fails the baseline gate after eligible data accrue,
train a new candidate under a frozen protocol; do not relax the approved
threshold by editing a report. The collector must continue capturing source
timestamps and action evidence each session. On 2026-12-07, eleven evidence
files were SHA-256 verified in the integration worktree, then only the P3
collector was moved to that mount. Its Docker healthcheck now flags stale,
failed or overdue collection; the original files remain retained in the P3
worktree.
The 2026-12-07 portable evidence bundle and restore drill passed for four
frozen files, but its second copy is still on the same host. A preregistered
research-only Ridge shrinkage probe reached 2/5 exploratory folds below the
zero-return baseline and missed it overall; no P3 candidate was promoted.
The [future verified candidate protocol](p3-candidate-protocol-20261207.md)
fixes the comparison before more live data accrue. The
[pre-gate review inventory](p3-p5-pregate-review-20261207.md) lists independent
P4 accounting and P5 recovery evidence that can be prepared now. The owner
changed the backup scope to [same-host P3 evidence copies](p3-local-backup.md)
on 2026-12-07. A create-only four-file bundle and disposable restore passed;
the backup service is healthy. Its interval was shortened to five minutes on
2026-12-08 after a new Gold/action pair was captured. Host/storage-device loss remains outside
this backup's protection and must not be reported as full DR.
The Telegram notifier was activated on
2026-12-07 after a single test message was acknowledged by Telegram. A
separately approved isolated alert/recovery drill was acknowledged by Telegram
and the owner confirmed both messages. Only P3 collector incidents use this
channel. P2/P5 operations routing and same-host backup capacity monitoring
were activated on 2026-12-09; the Telegram API acknowledged a separate
alert/recovery delivery drill. Owner receipt confirmation and named on-call
handoff remain open.

Update 2026-12-10: the [P2 coordinated backup](p2-coordinated-backup-20261210.md)
now runs every 12 hours with quiet-point checks across Kafka, Spark checkpoint
and PostgreSQL; a produced bundle passed an isolated restore and duplicate
replay. The source topic had already expired some records under its previous
seven-day retention. The 180-day setting applies prospectively and the bundle
supports checkpoint resume, not replay of expired records. Full P3–P5 recovery
and owner acceptance remain open.
The rolling daily holdout is unsuitable as the new candidate's development
boundary. A separate preregistered cohort starts 2026-12-07 and can first be
frozen after the 2027-02-05 EOD, provided all 42 sessions and action evidence
pass; its new holdout starts 2027-02-08. An action exclusion or missing session
can still leave the five-fold gate closed.

## Verification and release boundary

CI on this branch must cover syntax/configuration, all unit suites, clean DB
migration apply/rollback/reapply, P4 ledger integrity, P3 image entrypoints,
P5 API/browser/failure drills and all image scans. A passing CI run makes the
combined code reviewable. It does not open the holdout or start paper mode.
The integrated commit `ddc8fd50` passed all seven CI jobs on 2026-12-06.
The existing evidence collector remained healthy on its original checkout
and reported one contiguous timely Gold/action session out of the required
30. A read-only audit of its latest frozen 2026-12-04 manifest with the
integrated P3 code exited 2 with `NO_POINT_IN_TIME_WINDOW`,
`NO_VERIFIED_CORPORATE_ACTION_WINDOW`, `INSUFFICIENT_VERIFIED_FOLD_DATA` and
`NO_VERIFIED_DEVELOPMENT_EVALUATION`. The holdout release and independent
reviewer decision is also pending. These are current no-go results, not CI
failures.
Before a candidate is considered for promotion, rerun `p3_gate_audit.py`
against the latest frozen daily manifest and action directory, then validate
the candidate and prospective report with the approved owner policy. Review
the exact manifest, model, code and evidence hashes. Use the P4 acceptance
audit and P5 UAT checklist only after those prerequisites have passed.
