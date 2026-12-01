# P3 implementation — research candidates and promotion boundary

Updated: 2026-12-02. Branch: `upr/p3-ml-validation`, stacked on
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
window is observed and clean. It drops incomplete cross-symbol dates before
the five shared walk-forward folds; the report records the excluded row count.
The registry rejects the retrospective mode even if approval flags are set.
The audit requires matched action observations for each symbol/session,
recorded after quality-approved Gold and before the following
open and present by manifest freeze time. It excludes the prior label and
the action date plus ten following feature sessions. An action-free eligible
suffix needs two later sessions to verify the next target's action observation.
Historical action downloads remain research evidence, not point-in-time proof.
On 2026-12-01 UTC, the targeted replay of 2026-11-30 completed with a passed
quality run and ten Gold rows. It was published after the next open and cannot
count as point-in-time evidence. The P2 Spark image now packages the Gold job;
the project Spark and monitor containers were healthy after its deployment.
Future sessions still need a timely publisher plus action capture before each
next open. These operations are currently manual; no 30-session new window
exists yet. Five folds also need enough earlier verified training rows;
30 eligible sessions are a minimum gate, not a guarantee that each fold fits.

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
The `paper` transition is closed while the prospective RMSE limit is pending;
`champion` additionally requires approved monitoring alert limits and holdout
release. Synthetic transition tests inject an approved future policy; they
are not release evidence.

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
collection, owner-approved alert limits and response drills remain unverified.
Project MLflow tracking and calibrated uncertainty remain unverified. Do not infer
pilot readiness from code tests or synthetic approval fixtures. Signal publication
remains gated by P4 risk/backtest work.

## New-data monitoring and owner decisions

`scripts/p3_monitor.py` compares feature distributions in the development
part of a frozen reference manifest with sessions strictly after its cutoff in
a later manifest. It creates a report once, records both fingerprints and
never scores holdout labels. With no new Gold sessions it exits 2 and reports
`no_new_sessions`. PSI and missingness are descriptive until owner-approved
alert thresholds and live collection are available.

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
on 2026-12-02; prospective RMSE and monitoring alert limits remain unapproved;
the current Gold contract does not retain split/dividend observations. No
champion can be justified until that evidence, prospective confirmation and a
candidate outperforming the development baseline exist.
