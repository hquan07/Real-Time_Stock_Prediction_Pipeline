# P3 implementation — research candidates and promotion boundary

Updated: 2026-12-06. Branch: `upr/p3-ml-validation`, stacked on
`upr/p3-preflight` while PR #7 is open.

## Scope and data boundary

The first P3 slice consumes only the frozen YFinance daily Gold manifest from
[P3 preflight](p3-preflight.md). It checks the snapshot fingerprint, passed
quality/availability metadata, universe, row count and duplicate sessions.
The source is retrospectively retrieved, so the report is **research only**.
Historical point-in-time availability and corporate-action observations remain
unproved. The core owner policy was approved on 2026-12-02, after this
historical snapshot. The last 30 sessions start on 2026-10-16 and are sealed before
feature or target generation. Research candidate models may be stored locally;
none is activated and no signal is published.

The versioned [feature contract](../packages/pipeline/src/stock_pipeline/ml/research_feature_contract.json)
defines the seven price features, units, lookback, null policy and one-session
log-return target. Feature calculation is grouped by ticker. The as-of path
filters future rows before calculation and emits no target; fixture parity
against the offline path is tested. Ridge fits its scaler inside every
per-symbol training fold. Random Forest has no scaler.

Five expanding walk-forward folds share the same date boundaries across all
ten symbols. A row whose next-session label reaches validation is purged from
training. Each fold compares Ridge and Random Forest with zero return,
previous close and five-session moving-average baselines; metrics cover return
RMSE/MAE, direction accuracy with coverage, each symbol and volatility regime.
Flat predictions have zero direction coverage and no direction accuracy.
The report now also includes a binned out-of-fold mean-return calibration
diagnostic. It measures bias; it does not certify prediction intervals or
uncertainty calibration.

## Reproduce locally

The manifest and report are ignored local research artifacts. Run only from a
clean checkout; pass its exact commit SHA. The initial evaluation used the
project Spark image with Python 3.8.10, pandas 2.0.3, NumPy 1.24.4 and
scikit-learn 1.3.2. Candidate training now uses the dedicated
`infrastructure/docker/ml-p3/Dockerfile`: Python 3.12 base image pinned by
digest and resolved packages pinned in `requirements-ml-p3.lock`. Loading a
champion from a different Python/NumPy/pandas/scikit-learn/joblib runtime fails.

```bash
git status --porcelain
P3_CODE_SHA="$(git rev-parse HEAD)"
docker run --rm --user "$(id -u):$(id -g)" --entrypoint python3 \
  --volume "$PWD:/workspace:ro" \
  --volume "$PWD/backups:/out:rw" \
  --workdir /workspace \
  --env PYTHONPATH=/workspace/packages/pipeline/src:/workspace \
  stock-market-price-spark:dev scripts/p3_research_evaluate.py \
  --manifest /out/p3-research-manifest-20261127.json \
  --report /out/p3-development-evaluation-20261127.json \
  --code-sha "$P3_CODE_SHA"
```

The report write is create-only. A rerun needs a new output name. Source data,
registry and holdout are not mutated by the evaluation command.

### Historical rehearsal while new sessions accrue

Use the latest frozen Gold research manifest to exercise the complete feature,
five-fold model and gate-audit path now. Keep the historical evidence directory
read-only and write rehearsal reports to a separate ignored directory. For
example, when the P3 collector still holds the evidence in its original worktree:

```bash
P3_EVIDENCE_DIR=/absolute/path/to/p3-acceptance/backups
test -z "$(git status --porcelain)"
mkdir -p backups/p3-historical-tests
docker build -t stock-p3-ml:dev -f infrastructure/docker/ml-p3/Dockerfile .
docker run --rm --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$PWD:/workspace:ro" \
  -v "$P3_EVIDENCE_DIR:/evidence:ro" \
  -v "$PWD/backups:/out:rw" \
  -w /workspace -e PYTHONPATH=/workspace/packages/pipeline/src:/workspace \
  stock-p3-ml:dev scripts/p3_historical_rehearsal.py \
  --manifest /evidence/p3-research-manifest-20261206.json \
  --actions-dir /evidence/p3-actions \
  --output-root /out/p3-historical-tests \
  --code-sha "$(git rev-parse HEAD)"
```

Each run creates a new directory with `evaluation.json`, `gate-audit.json` and
`summary.json`. A successful rehearsal means the research pipeline ran and the
holdout stayed sealed; its audit is **expected to exit 2** because a
retrospective evaluation cannot satisfy the verified-development gate. The
summary explicitly marks both 30-session windows as **not credited**. Historical
sessions may be used for engineering tests, baseline comparison and diagnosis,
but neither retrieval timestamps nor action observations may be backdated to
make them count as timely evidence. Keep the Airflow EOD publisher and P3
collector running independently for new XNYS sessions; the collector's daily
manifests and action snapshots remain the source for the later `--verified-only`
evaluation and separate prospective confirmation.

`scripts/p3_gate_audit.py` compares each Gold row's quality-approved
availability with 09:30 New York time on its next observed XNYS session. It
does not read return labels. Run it with the frozen manifest and a development
report to see machine-readable no-go codes:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/backups:/out:ro" stock-p3-ml:dev \
  python scripts/p3_gate_audit.py \
  --manifest /out/p3-research-manifest-20261127.json \
  --evaluation /out/p3-development-evaluation-20261127.json
```

Exit 2 is expected until an eligible window exists. On the 2026-11-27 frozen
snapshot, each of the ten symbols has **0/251** comparable sessions approved
before the next open and a contiguous eligible suffix of zero. The action
audit also has no timely observation files. The no-go codes include
`NO_POINT_IN_TIME_WINDOW`, `NO_VERIFIED_CORPORATE_ACTION_WINDOW`,
`NO_VERIFIED_DEVELOPMENT_EVALUATION` and
`NO_MODEL_BEATS_BASELINE_IN_ALL_FOLDS`. Backfilling again cannot change the
historical availability of those bars.

To accumulate prospective evidence, run the existing P1 EOD publisher after
the 3-hour close grace period on each completed XNYS session and before the
next open; keep the worker, quality and Gold path healthy. This is an operator
runbook, not an enabled schedule:

```bash
docker compose --env-file .env --profile p1 run --rm --no-deps \
  --entrypoint python market-price-worker \
  -m stock_pipeline.ingestion.market_price.publish_yfinance
```

Freeze a **new** Gold manifest after enough consecutive sessions have accrued
and rerun the gate audit. Do not rewrite retrieval or quality timestamps on
old rows. The current sealed holdout must not be scored for model tuning.
For each new session, after Gold quality passes and before the next XNYS open,
freeze a separate, create-only YFinance split/dividend observation tied to
the exact Gold event IDs and quality run IDs:

```bash
docker compose --env-file .env --profile p1 run --rm --no-deps \
  --user "$(id -u):$(id -g)" \
  --volume "$PWD:/workspace:ro" --volume "$PWD/backups:/out:rw" \
  --workdir /workspace --env PYTHONPATH=/workspace/packages/pipeline/src \
  --entrypoint python market-price-worker \
  scripts/p3_capture_actions.py --session YYYY-MM-DD \
  --output-dir /out/p3-actions
```

Pass `--actions-dir /out/p3-actions` to the gate audit, development evaluator
and candidate creator when using the new manifest. Add `--verified-only` to
the evaluator and candidate creator when there are at least 30 complete
attested development sessions before the sealed holdout. This mode keeps only
rows whose feature Gold was available before the next open and whose action
window is observed and clean. The filter retains eligible rows for unaffected
symbols on the same date. The five shared walk-forward folds use date boundaries
chosen from availability counts before reading losses. Each fold retains at
least 20 purged training rows and two validation rows per symbol. The report
records coverage per symbol and the excluded row count.
The registry rejects the retrospective mode even if approval flags are set.
The audit requires matched action observations for each symbol/session,
recorded after quality-approved Gold and before the following
open and present by manifest freeze time. It excludes the prior label and
the action date plus ten following feature sessions. A forecast row needs
observations for its prior ten XNYS sessions through its target session.
The coverage gate counts timely observations, including confirmed actions.
Historical action downloads are retrospective research evidence.
On 2026-12-01 UTC, the targeted replay of 2026-11-30 completed with a passed
quality run and ten Gold rows. It was published after the next open and cannot
count as point-in-time evidence. The P2 Spark image now packages the Gold job;
the project Spark and monitor containers were healthy after its deployment.
Future sessions still need a timely publisher plus action capture before each
next open. The P3 collector described below now runs for future sessions;
no 30-session new window exists yet. Five folds also need enough earlier verified training rows;
30 eligible sessions are a minimum gate, not a guarantee that each fold fits.

## Recovery and prospective collection, 2026-12-06

The project monitor reported `eod_session_stale`: Gold ended at 2026-12-01
while 2026-12-04 was expected. An initial direct publication of 2026-12-04
was rejected for all ten symbols with `missing_bars`; its failed quality run
and ten DLQ records remain as audit evidence. An audited historical replay of
2026-12-02 and 2026-12-03 passed quality (20/20), followed by a new
2026-12-04 run that passed (10/10). Gold then held 10 symbols on each of
2026-12-01 through 2026-12-04, with no missing sessions in the newly frozen
252-session manifest. The project monitor had no active alerts, zero lag and
zero pending DLQ records after recovery. The replayed sessions remain late;
their retrieval/quality timestamps have not been changed.

The create-only action observation for 2026-12-04 was frozen at
2026-12-06 02:29 UTC, before the next XNYS open. It matched all ten passed
Gold bars and reported zero action symbols. The original P3 evidence directory
also holds a copy of this file; it must be retained with the database and
future observations. The earlier 2026-12-01 observation does not bridge the
missing 2026-12-02/03 action evidence.

`scripts/p3_collect_eod.py` now checks that the previous XNYS Gold session
has a complete passed universe before publishing the latest completed session.
It waits for the current quality run, verifies Gold, then calls the action
capture before the next open. A rerun validates an existing immutable action
file against Gold lineage. `p3_capture_actions.py` itself rejects a late
observation, including a fetch that crosses the next-open cutoff. The
`p3-eod-evidence` Compose service polls this workflow every 15 minutes under
the optional `p3` profile. It was started for the existing project on
2026-12-06 and its first cycle returned `already_captured` for 2026-12-04.
On 2026-12-07, the eleven existing P3 evidence files were copied into the
`upr/p3-p5-integration` worktree and verified byte-for-byte with SHA-256; the
originals were retained. A one-shot `--evidence-only` run against the copy
confirmed 1/30 timely Gold and action sessions. Only the `p3-eod-evidence`
container was then recreated with the integrated source and evidence mount;
Airflow and the other project services were left running. Its initial log and
Docker healthcheck both reported the same 1/30 count and healthy status.
The collector writes one immutable manifest per session under
`backups/p3-daily-manifests/` after verifying its action snapshot. Each cycle
reports the contiguous Gold and action coverage in its logs. Run
`scripts/p3_gate_audit.py` against the latest daily manifest to see eligible
development rows per symbol and whether five purged folds can be planned.

The collector atomically replaces the **mutable operational** file
`backups/p3-collection-status.json` after every cycle; it does not rewrite
the create-only action snapshots or manifests. Docker healthcheck
`scripts/p3_evidence_health.py` checks that the status is fresh, matches the
expected XNYS session and points to present evidence. When Airflow Gold is
still missing two hours after its 01:00 UTC schedule, it reports
`p3_gold_or_action_overdue`, leaving time before the next regular XNYS open
to investigate. A failed capture or stale collector also marks the container
unhealthy. The separate Telegram notifier now forwards collector alert changes
and recovery; operators still inspect Docker health and the frozen evidence.

After integration, start only the collector service against the existing
project network (do not remove orphan containers):

```bash
docker compose --env-file .env --profile p3 up -d --no-deps p3-eod-evidence
docker compose --env-file .env --profile p3 logs --tail 20 p3-eod-evidence
docker inspect real-time_stock_prediction_pipeline-p3-eod-evidence-1 \
  --format '{{.State.Health.Status}}'
```

For a worktree without its own ignored `.env`, point `--env-file` to the
existing project `.env` and pass `-p real-time_stock_prediction_pipeline` so
Compose updates the same collector rather than creating another project.
Never remove the original evidence files until a separate durable backup has
been verified.

If the collector reports a missing previous session, use the audited P2
historical replay for that specific session, inspect its quality run, then
retry the collector. A replayed bar cannot be promoted as timely evidence.
Since 2026-12-06, Airflow owns EOD publication. The deployed collector uses
`--evidence-only` and returns `awaiting_gold` until Airflow's quality run passes.
It then captures actions and freezes the daily manifest. This preserves a
single scheduled publisher and lets the collector retry after materialization.

The new frozen manifest `p3-research-manifest-20261206.json` has 2,520 rows,
complete Gold coverage and fingerprint
`0344177b9815bdb3b21d416e4b8bd310026d4ee4c6cd42c32dacc53813707a2e`.
Its read-only gate audit, with the available action observations, still returns
`NO_POINT_IN_TIME_WINDOW` and `NO_VERIFIED_CORPORATE_ACTION_WINDOW`.
The audit uses actual XNYS opens, so a missing Gold date cannot extend the
deadline or bridge a gap. The minimum of 30 consecutive timely Gold and action
observations does not guarantee enough clean development rows after action
exclusions and the holdout boundary. The evaluation and prospective
confirmation gates, holdout release and independent review remain open. The
owner approved the numeric limits under `P3-OWNER-2026-12-06-01`.

## Development diagnosis while timely sessions accrue

The separate historical rehearsal on the 2026-12-04 frozen manifest used
2,110 development feature rows and five sealed-holdout-free folds. Overall
return RMSE was `0.02116` for zero-return/previous-close, `0.02292` for Random
Forest and `0.02614` for Ridge. The two learned models missed the best
baseline in every fold; the Random Forest overall error was 8.3% higher and
Ridge 23.6% higher. Each of the ten symbols also had a worse learned-model
RMSE than its best baseline. This is evidence for investigation, not proof of
which feature or fitting choice caused the gap.

Before a new candidate is frozen, inspect feature/target timing and the
per-symbol residuals, then preregister a small candidate set with inner
purged time-series selection for regularization, training window and
prediction shrinkage. Keep the existing outer development folds and sealed
holdout out of that selection. Re-evaluate against the same three baselines
and action exclusions. If no model strictly wins every required fold, retain
the `no champion` outcome rather than weakening the approved gate.

A single exploratory nested probe now uses two purged inner folds to choose
Ridge regularization from `1, 10, 100, 1000` and prediction shrinkage from
`0.1, 0.25, 0.5, 1.0` inside each outer training period. It never reads the
sealed holdout, registers a model or claims timely availability. On the frozen
historical manifest, the probe was strictly below zero-return RMSE in **2/5**
outer folds; overall RMSE `0.02117` was slightly above the `0.02116` baseline.
This is still `no champion`. The already inspected historical outer folds are
exploratory; do not repeatedly tune against them and call the result an
untouched test. Run a fresh `--verified-only` evaluation after timely sessions
accrue. Reproduce the research-only probe from a clean checkout:

```bash
docker build -t stock-p3-ml:dev -f infrastructure/docker/ml-p3/Dockerfile .
docker run --rm --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$PWD:/workspace:ro" -v "$PWD/backups:/out:rw" \
  -w /workspace -e PYTHONPATH=/workspace/packages/pipeline/src:/workspace \
  stock-p3-ml:dev scripts/p3_nested_research_probe.py \
  --manifest /out/p3-research-manifest-20261206.json \
  --report /out/p3-nested-probe-20261207.json \
  --code-sha "$(git rev-parse HEAD)"
```

The report is create-only; choose a new filename for each rerun.

### P3 evidence export and restore drill

`scripts/p3_evidence_backup.py` copies only frozen action snapshots, daily
manifests and research manifests to a **new** bundle directory. It verifies
file sizes and SHA-256 before reporting success; restore requires a new target
and never overwrites live evidence. The mutable collection status file is not
part of the evidence bundle. The Gold database and code revision need their
separate P5 backup and Git records for full recovery.

```bash
python3 scripts/p3_evidence_backup.py create --source backups \
  --bundle /path/to/separate-storage/p3-evidence-YYYYMMDD
python3 scripts/p3_evidence_backup.py verify \
  --bundle /path/to/separate-storage/p3-evidence-YYYYMMDD \
  --manifest-sha256 YOUR_RECORDED_MANIFEST_SHA256
python3 scripts/p3_evidence_backup.py restore \
  --bundle /path/to/separate-storage/p3-evidence-YYYYMMDD \
  --destination /tmp/p3-evidence-restore-YYYYMMDD \
  --manifest-sha256 YOUR_RECORDED_MANIFEST_SHA256
```

Record the returned manifest SHA-256 separately from the bundle. A 2026-12-07
drill exported four files through session 2026-12-04 to the original project's
ignored `backups/p3-evidence-bundles/20261207T044831Z/` directory, verified
them and restored them to a disposable directory. Its recorded manifest SHA-256
is `101bb927526c146e092242829bee321855c70a427c4344f274a1e7823458c1ef`.
This is a second copy on the **same host**. The owner later chose a scheduled
same-host backup for the current research scope; see
[P3 local backup](p3-local-backup.md) for the active service and restore result.

### Optional S3/MinIO transfer and Telegram alert delivery

The earlier off-host option is retained as code but is not required for the
current local research scope. `scripts/p3_s3_backup.py` creates a new bundle, uploads a unique
object using AWS CLI v2, checks remote size and SHA-256 metadata, downloads it,
verifies its checksum and restores the bundle into a disposable directory.
`scripts/p3_backup_cycle.py` records one create-only receipt per latest
complete session and skips an already verified session. It does not remove
old objects; retention/versioning belong to the remote bucket policy.

Configure AWS CLI credentials locally for a least-privilege storage identity;
do not add keys to `.env`, command arguments, Git or logs. Use a trusted HTTPS
endpoint for MinIO or omit `--endpoint` for AWS S3:

```bash
python3 scripts/p3_backup_cycle.py --source backups \
  --receipt-dir backups/p3-offhost-receipts \
  --bucket YOUR_BUCKET --prefix p3/evidence \
  --endpoint https://YOUR_MINIO_ENDPOINT
```

As of 2026-12-07 there is no second host/NAS or external S3 account, and this
machine has no AWS CLI installation. The transfer has therefore **not** run
against a real off-host destination. The owner selected the same-host copy
instead; the [earlier storage decision](p3-offhost-storage-decision.md) is
superseded for this research scope.

If the owner later adds off-host storage, run the command on an hourly operator
timer after the first real `off_host_restore_verified` receipt. A local mock
test does not establish remote delivery. A missing receipt for a new complete
session is an incident only when this optional transfer is activated. Machine
loss recovery would also require PostgreSQL, checkpoint, registry, model and
secret copies outside that machine.

Telegram delivery is an opt-in Compose profile. Create the bot and chat,
place only the bot token in ignored `secrets/p3-telegram-bot-token` with mode
600, set `P3_TELEGRAM_CHAT_ID` in ignored `.env`, and start only the notifier.
Both files must be in the **same checkout as this `docker-compose.yml`**.
The `upr/p3-p5-integration` worktree has its own ignored `.env`; editing the
separate `main` checkout's `.env` does not configure this notifier:

```bash
docker compose --env-file .env --profile p3-alert up -d --no-deps p3-evidence-telegram
docker compose --env-file .env --profile p3-alert logs --tail 20 p3-evidence-telegram
```

The notifier reads the collector health report every five minutes, sends an
alert when the code set changes and a recovery message when it clears. It
persists only delivered state and retries failed delivery. On 2026-12-07 the
bot token passed Telegram `getMe`, one chat was selected from the owner's
`/start` message, a test `sendMessage` was acknowledged, and the notifier
started with the collector healthy. With explicit owner approval, an isolated
state under the notifier container's `/tmp` sent one synthetic alert and one
recovery message; both were acknowledged by Telegram and the owner confirmed
receipt of both. The real collector stayed healthy at 1/30 and its status was
not modified. This verifies external delivery for the P3 collector; broader
P2/P5 incident routing and on-call ownership remain separate pilot gates.

## Prospective confirmation workflow

The daily collection manifests use a rolling historical holdout for health
and availability audits. They are **not** the preregistered future candidate
dataset. The separate
[fixed future development protocol](p3-candidate-protocol-20261207.md) starts
with the unobserved 2026-12-07 session and ends its 42-session development
cohort at 2027-02-05; its new sealed holdout begins 2027-02-08. After that
last development EOD passes quality, run
`scripts/p3_freeze_verified_development.py --manifest <new-path>` once. The
script rejects an early or incomplete snapshot and will not overwrite an
existing manifest. The verified evaluator and candidate creator reject the
older rolling manifests. This keeps the prior historical holdout out of the
new development cohort.

Use `scripts/p3_prospective.py` in the P3 ML image after a candidate reaches
`validated`. Pass `--registry`, `--version` and a new `--directory` to each
command.

1. Run `freeze` to write `protocol.json`. It binds the checked candidate bundle
   to the next 30 XNYS target sessions.
2. Run `capture --session YYYY-MM-DD --manifest <frozen-eod-manifest>` after
   quality passes for each feature session and before the target opens. The
   command writes one file with the candidate and baseline forecasts, tied to
   the Gold event and quality run. Capture has its own schedule after validation.
3. Run `score --manifest <later-frozen-manifest> --actions-dir <observations>`
   once passed Gold and the action observation for the final target are present. The report lists
   missing forecasts and exclusions, scores identical rows for every method,
   and records the model, protocol, forecast and label fingerprints.
4. Use `scripts/p3_registry.py --to paper --approval-file <approval.json>
   --prospective-report <directory/report.json>` once the owner has approved
   the RMSE limit. The CLI verifies the local evidence file hashes and the
   registry checks the candidate, session count, and measured RMSE.
5. After the owner records the holdout release and monitoring limits, the
   designated independent reviewer can use `--to champion --approval-file
   <review-approval.json> --review-report <review-artifact>`. The release and
   review records must name the same model and original manifest. The reviewer
   must differ from the approvers of prior promotion steps.

Keep the protocol and forecasts in owner-controlled storage. Create-only applies
to the commands, and artifact hashes support review of the archived files.
The running Compose collector gathers Gold and corporate actions. A real
forecast capture begins once there is an eligible validated candidate. The
current holdout remains sealed.

## Candidate training and inference

The legacy `run_train.py` path is retired and fails closed. Its old 80/20 split,
row-order walk-forward and `latest.json` auto-activation cannot be used for P3.
The legacy registry rejects writes by default. Training and signal DAGs have
no schedule and start paused; direct legacy signal generation also fails
closed. These changes must be deployed before any old Airflow DAG resumes.

The P3 candidate workflow reads the same fingerprint-checked, quality-passed
Gold manifest as evaluation. It fits one model per symbol only on development
rows and saves each candidate without activation. The local, ignored bundle
contains model files, SHA-256 checksums, evaluation, feature contract, pinned
runtime lock, model card and a mutable audit status. `champion.json` is created
only after `candidate → validated → paper → champion` approvals; pointer
replacement and rollback are atomic. The current retrospective evaluation is
rejected at the first transition even if an approval record claims otherwise.
Only owner-controlled local bundles may be loaded because joblib uses pickle.
When an explicit `--mlflow-uri` is supplied, candidate creation records
lineage, fold/overall metrics and research-only tags through the MLflow REST
tracking API, then links the returned run ID to the local candidate. A failed
tracking request leaves the candidate unlinked; the `validated` transition
requires a linked run. MLflow is a metrics tracker here; the local registry
owns approval state and model bytes. Candidate creation reads the persisted
run back and verifies lineage and overall RMSE/MAE before linking it. A
disposable MLflow 2.10.2 server with its own SQLite database passed the
create/log/read-back path on 2026-12-02; the project MLflow service and a real
candidate tracking run remain unverified. The API
path and JSON contract follow the
[official MLflow REST reference](https://mlflow.org/docs/latest/api_reference/rest-api.html).

```bash
docker build -t stock-p3-ml:dev -f infrastructure/docker/ml-p3/Dockerfile .
P3_CODE_SHA="$(git rev-parse HEAD)"
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/backups:/out:rw" \
  stock-p3-ml:dev python scripts/p3_create_candidates.py \
  --manifest /out/p3-research-manifest-20261127.json \
  --registry /out/p3-candidate-registry \
  --model ridge --code-sha "$P3_CODE_SHA"
```

Use `scripts/p3_registry.py --registry <path> --version <version>` to inspect a
candidate. A future transition requires a separate approval JSON file with
approver, decision ID and gate evidence; the CLI and registry reject the
current retrospective candidates. Promotion records are operator-supplied,
so production identity verification and external review remain necessary.
The `paper` transition requires a prospective report meeting the approved RMSE
limit. `champion` additionally requires holdout release and independent review.
Synthetic transition tests exercise the approval path with fixture evidence.

P3 research inference requires an explicitly approved champion, a completed
as-of session and availability cutoff. It reads only passed YFinance daily
Gold, deduplicated by symbol/session, checks that all requested symbols have
as-of features, and returns prediction lineage (`event_id`, quality run,
model/data/code/feature versions). It has no fallback model and cannot persist
predictions or publish signals before P4. On today's candidate registry it
correctly returns `No approved P3 champion`.

On the frozen 2026-11-27 manifest, the dedicated runtime created one Ridge
and one Random Forest candidate at code commit `12d8f601`; each bundle has ten
symbol models and passed checksum inspection. Both remained in `candidate`
with zero approval events; neither `champion.json` nor legacy `latest.json`
was created. The development baseline gate was 0/5 folds for each model.

## Initial result and next gates

The frozen 2,520-row manifest produces 2,110 development feature rows. Across
five folds, 1,750 validation predictions per method were evaluated. Initial
overall return RMSE: previous-close/zero-return 0.02119, Random Forest 0.02328,
Ridge 0.02614 and moving-average-5 0.03129. Both trained models miss the best
baseline overall. These are retrospective development results only; the
holdout remains unopened and no model is promotion eligible.

The code path for research candidate creation, governance and fail-closed
inference is implemented. **P3's release gate is still closed.** The current
snapshot is a historical retrieval, not point-in-time data; both models miss
the best development baseline in all five folds. The approved corporate-action
and core quality/performance policy has no matching action observations or
prospective Gold window yet. No prospective confirmation window has accrued, the sealed holdout
has not been opened, and no champion/rollback drill can be exercised on a
genuinely eligible model. `research_diagnostics.py` can calculate feature
missingness, population stability index and matched post-label error; live
collection and alert response drills remain unverified.
Project MLflow tracking and calibrated uncertainty remain unverified. Do not infer
pilot readiness from code tests or synthetic approval fixtures. Signal publication
remains gated by P4 risk/backtest work.

## New-data monitoring and owner decisions

`scripts/p3_monitor.py` compares feature distributions in the development
part of a frozen reference manifest with sessions strictly after its cutoff in
a later manifest. It creates a report once, records both fingerprints and
never scores holdout labels. With no new Gold sessions it exits 2 and reports
`no_new_sessions`. With the approved limits, it reports feature alerts and
returns exit 2 when any limit is exceeded or a required metric is unavailable.
Use `--registry` and `--version` together to check age against a verified model
bundle and enforce a match with its training manifest.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/backups:/out:rw" stock-p3-ml:dev \
  python scripts/p3_monitor.py \
  --reference-manifest /out/p3-research-manifest-20261127.json \
  --observed-manifest /out/<new-frozen-manifest>.json \
  --report /out/<new-monitor-report>.json
```

The approved core corporate-action handling and numerical gates are in
[P3 owner policy](p3-owner-policy.md). Its core research gates were approved
on 2026-12-02. The owner approved prospective RMSE and monitoring limits on
2026-12-06. The Gold contract uses a separate split/dividend evidence file.
Champion approval still requires the prospective report, a candidate that
outperforms the development baselines, holdout release and independent review.
