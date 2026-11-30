# P3 implementation — development evaluation slice

Updated: 2026-11-30. Branch: `upr/p3-ml-validation`, stacked on
`upr/p3-preflight` while PR #7 is open.

## Scope and data boundary

The first P3 slice consumes only the frozen YFinance daily Gold manifest from
[P3 preflight](p3-preflight.md). It checks the snapshot fingerprint, passed
quality/availability metadata, universe, row count and duplicate sessions.
The source is retrospectively retrieved, so the report is **research only**.
Historical point-in-time availability and a corporate-action policy remain
unproved. The last 30 sessions start on 2026-10-16 and are sealed before
feature or target generation. No model is saved or activated; no signal is
published.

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

## Reproduce locally

The manifest and report are ignored local research artifacts. Run only from a
clean checkout; pass its exact commit SHA. The project Spark image currently
supplies Python 3.8.10, pandas 2.0.3, NumPy 1.24.4 and scikit-learn 1.3.2.
The image tag is not yet an immutable ML environment lock.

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

The report write is create-only. A rerun needs a new output name or an explicit
manual removal of the old local report. Source data, registry and holdout are
not mutated by the evaluation command.

## Initial result and next gates

The frozen 2,520-row manifest produces 2,110 development feature rows. Across
five folds, 1,750 validation predictions per method were evaluated. Initial
overall return RMSE: previous-close/zero-return 0.02119, Random Forest 0.02328,
Ridge 0.02614 and moving-average-5 0.03129. Both trained models miss the best
baseline overall. These are retrospective development results only; the
holdout remains unopened and no model is promotion eligible.

To finish P3, connect the Gold/as-of contract to the production training and
inference entrypoints; remove legacy sample fallback and mismatched stream
source. Add a pinned ML image and governed candidate artifact bundle with
scaler, contract, data/code lineage, checksums, approval states, atomic
activation and rollback. Define owner-approved metrics and corporate-action
policy, obtain a prospective confirmation window, then open the sealed holdout
once for a release candidate. Add calibration, drift and missingness monitoring
and a model card. Signal publication remains gated by P4 risk/backtest work.
