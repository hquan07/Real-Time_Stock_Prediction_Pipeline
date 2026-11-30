# P3 preflight — EOD research dataset and evaluation boundary

Updated: 2026-11-30. Branch: `upr/p3-preflight`, based on P1 in `main`.

## Dependency and activation decision

P3 feature engineering and model evaluation use passed YFinance Gold from
`market_price_gold_bars`. The P2 Spark sink is a materialized copy, not a new
source of price truth, so P3 can be developed independently while PR #5 and
PR #6 remain open. If a later P3 task consumes `market_price_stream_bars`,
merge the two P2 PRs and rebase before that integration. Do not deploy an ML
runtime from the current `main` alone: its legacy training and signal DAGs
still have automatic schedules. PR #5 disables those schedules; new P3
training/evaluation DAGs must start paused and require promotion gates.

## Research dataset contract, version 1

| Decision | Preflight rule |
| --- | --- |
| Source | `market_price_gold_bars`, `source='yfinance'`, `interval='1d'`, joined to a passed quality run; fixture and legacy stream are excluded. |
| Universe | The ten default P1 research symbols, unless a new versioned universe decision is recorded. No pooled 60-row shortcut. |
| Target | Next completed XNYS session's log close-to-close return for the same symbol. The final row of each symbol has no target. |
| Information cutoff | A feature may use only bars with `as_of_time <= prediction_cutoff`. `event_time_utc` labels a session and is not an availability timestamp. |
| Price basis | P1 fetches unadjusted OHLCV (`auto_adjust=False`). Corporate-action adjustment/exclusion is unresolved; these bars are research inputs only and cannot support a promoted backtest until a versioned policy and tests exist. |
| Initial inventory window | Last 252 completed XNYS sessions ending on an explicit cutoff session, all ten symbols. Reserve the latest 30 sessions as an untouched evaluation window. These are engineering coverage defaults, not approved model-performance thresholds. |
| Evaluation design | Chronological date boundaries shared across symbols, expanding or rolling folds within development data, purge/embargo at least the one-session target horizon, scaler fit inside each train fold, and no holdout use for tuning. |
| Baselines | Zero return, previous close and a moving-average predictor; report return RMSE/MAE, direction, and per-symbol/regime results. |
| Promotion | Preflight dataset readiness never promotes a model. Product/risk owner must approve performance and data-quality thresholds before `candidate → validated → paper → champion`; an untouched prospective confirmation window is needed before any pilot claim. |

Historical YFinance bars downloaded now acquire `as_of_time` when received
and quality-approved now. They cannot prove what a forecaster knew on the
historical session. Any experiment on such a backfill is labeled
**retrospective research**; it is not a point-in-time or live-performance
claim. The P3 implementation must retain both session time and availability
time, along with `event_id`, quality run ID, dataset fingerprint, code SHA and
feature contract version in every report.

## Read-only data gate and freeze procedure

Run the inventory from an environment with project PostgreSQL access:

```bash
PYTHONPATH=packages/pipeline/src python scripts/p3_data_preflight.py \
  --cutoff-session 2026-11-27 --require-ready
```

On this host the project Python dependencies are available in the P1 worker
image; mount the repository read-only and the ignored `backups/` directory
read-write when writing a manifest:

```bash
docker compose --env-file .env --profile p1 run --rm --no-deps \
  --user "$(id -u):$(id -g)" \
  --volume "$PWD:/workspace:ro" --volume "$PWD/backups:/out:rw" \
  --workdir /workspace --env PYTHONPATH=/workspace/packages/pipeline/src \
  --entrypoint python market-price-worker scripts/p3_data_preflight.py \
  --cutoff-session 2026-11-27 --require-ready \
  --manifest /out/p3-research-manifest-20261127.json
```

The command reads only passed YFinance Gold under a repeatable-read snapshot.
It reports per-symbol missing/duplicate sessions, bad availability lineage,
the last 30-session holdout boundary and a SHA-256 fingerprint of the eligible
rows. Exit 2 means the dataset is incomplete. When coverage passes, freeze a
local ignored manifest by adding
`--manifest backups/p3-research-manifest-20261127.json`. The command refuses
to write a manifest for incomplete data. Record its explicit cutoff and
`snapshot_at` before any tuning. Backfill only authentic YFinance bars using
the P1 historical CSV replay with a new run ID, then rerun the inventory; do
not relabel synthetic fixtures or overwrite Gold provenance. Fetching a
historical bar and passing quality today does not backdate its availability.

The first local inventory found **11 YFinance Gold rows for 10 symbols**;
AAPL had two sessions and the other nine symbols had one each. The current
train entrypoint requires at least 60 rows in total, but that threshold is
insufficient to establish per-symbol lookback, folds and holdout. The initial
gate correctly returned `data_ready=false`, exit 2.

For this research window, `scripts/p3_export_yfinance.py` fetched each symbol
once with explicit start/end dates and `auto_adjust=False`. It checked every
expected XNYS session and validated OHLCV against MarketPriceV1 before
writing an immutable CSV and SHA-256 metadata in ignored `backups/`. The 11
existing Gold bars matched the exported values. A project-only PostgreSQL
dump was saved at `backups/p3-preflight-stockdb-before-backfill-20261130.dump`
before replay. The CSV was published through the P1 audited historical replay
path with run ID `7d0a080446fe43d59cfa9131e9b684c8`. Quality passed all
2,520 records: 2,509 accepted, 11 duplicates, zero rejected. Gold now has
2,520 YFinance bars. The post-backfill inventory found exactly 252 sessions
for each of the ten symbols, zero gaps, zero duplicate sessions and zero
availability-lineage errors. The untouched 30-session holdout begins on
2026-10-16. The frozen local manifest is
`backups/p3-research-manifest-20261127.json`, with dataset fingerprint
`6b9848556e6c898d1ae02cf08133332ffdf0103da386a8187e26058773c42d16`.
The CSV, database dump and manifest are ignored local files, not committed.

The export and replay commands used the project container and local ignored
directory; repeat a replay only after comparing its CSV with existing Gold:

```bash
docker compose --env-file .env --profile p1 run --rm --no-deps \
  --user "$(id -u):$(id -g)" \
  --volume "$PWD:/workspace:ro" --volume "$PWD/backups:/out:rw" \
  --workdir /workspace --env PYTHONPATH=/workspace/packages/pipeline/src \
  --entrypoint python market-price-worker scripts/p3_export_yfinance.py \
  --cutoff-session 2026-11-27 \
  --output /out/p3-yfinance-252-sessions-20261127.csv

docker compose --env-file .env --profile p1 run --rm --no-deps \
  --user "$(id -u):$(id -g)" \
  --volume "$PWD:/workspace:ro" --volume "$PWD/backups:/out:ro" \
  --workdir /workspace --env PYTHONPATH=/workspace/packages/pipeline/src \
  --entrypoint python market-price-worker \
  -m stock_pipeline.ingestion.market_price.replay \
  /out/p3-yfinance-252-sessions-20261127.csv \
  --source yfinance --historical
```

The large run exposed a P1 worker issue: completing a quality run created
2,509 validated outbox rows, but the worker previously published one page
(100) and then waited for a new raw message. This branch changes it to drain
all pages after each processed record and adds a regression test. The
remaining 2,409 outbox messages were published using that helper in a
one-off project container; the pending count returned to zero. The running
long-lived worker still uses its previously built image until deployment of
the fix. P2 Spark subsequently reached zero Kafka lag, zero staged rows and
no monitor alerts; all 2,520 YFinance Gold rows were materialized. The CSV
checksum, all 2,520 deterministic event IDs and OHLCV values, and the frozen
manifest fingerprint were compared successfully after replay.

## First P3 implementation tasks

1. Replace cross-symbol forward/backward fill and per-ticker 80/20 splits
   with availability-aware, date-aligned folds; keep the holdout sealed.
2. Add a versioned feature contract, target and online/offline parity tests.
3. Make training, evaluation and inference read the same P1 Gold contract.
   The current batch inference path still reads `stock_prices_stream`.
4. Separate candidate persistence from activation. The current local registry
   rewrites `latest.json` when it saves a model, and fallback model loading is
   possible; neither is an approved promotion state.
5. Pin a dedicated ML runtime and persist model, scaler, dataset fingerprint,
   code SHA, fold metrics and approval record. Keep signal publication gated
   until P4 risk/backtest work.

This preflight populated local research Gold through the audited replay. It
did not change model artifacts or Airflow schedules. The gate to **start P3
code work** and the coverage gate to **run retrospective real-data
evaluation** are met. The gate to **activate a model** still requires P3
validation, a corporate-action policy, prospective confirmation and
owner-approved thresholds.
