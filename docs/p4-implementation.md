# P4 implementation — engineering and release status

Updated: 2026-12-05. Branch: `upr/p4-signal-backtest`, stacked on
`upr/p4-preflight` (PR #9). PR #10 is draft. Engineering progress does not
equal P4 release acceptance.

## Implemented

- `stock_pipeline.p4.contracts` defines immutable, versioned Gold, forecast,
  indicator, context and decision objects. Decisions retain model, feature,
  dataset, code, Gold and quality lineage. BUY/SELL require a future eligible
  session. Every decision is `research_only`; confidence is null until a
  validated mapping exists.
- `stock_pipeline.p4.indicators` calculates Wilder RSI(14) and SMA-seeded
  EMA MACD(12,26,9) from the latest 34 ordered Gold bars for one symbol.
  All 34 bars must have arrived by the cutoff and be marked action-clean.
  This stricter window is specific to P4 indicators; it does not change the
  P3 10-session feature policy.
- `stock_pipeline.p4.signals.decide` is a pure rule. Valid inputs can produce
  BUY, SELL or HOLD using explicit research thresholds. Missing forecast,
  late or mismatched Gold, unverified actions, missing features, stale model,
  distribution failure or risk block produce `NO_SIGNAL` with a reason code.
- `stock_pipeline.p4.backtest.run_research_backtest` replays an ordered,
  single-symbol, long-only fixture series. A decision after Gold availability
  can fill no earlier than the next bar's open. The caller must supply
  commission, slippage, lot size, order notional, volume and position caps.
  Decimal cash and position events and a deterministic run ID make the replay
  auditable. The report is always marked `research_only` and
  `performance_claim_eligible=false`. Liquidity sizing uses the previous
  completed session's volume, never the fill day's unknown total volume.
- `stock_pipeline.p4.research_adapter` reads the P3 quality-passed Gold frame
  at an explicit cutoff, verifies the exact trailing 34 XNYS sessions and
  their next-open availability, then matches each action snapshot to Gold
  lineage and observation time. A holiday gap, missing snapshot, split,
  dividend or late observation fails closed. The no-save P3 inference bridge
  converts exactly one matching result into a P4 forecast. P3 currently omits
  target session and forecast creation time; the adapter derives the next
  XNYS session and stamps the actual inference return time. It has no write
  path, and a missing champion remains a failed P3 result. The universe loader
  requires every named symbol and a complete matching action snapshot for
  each of the 34 sessions.
- `stock_pipeline.p4.research_ledger` can archive a research report once by
  run ID. The bytes and SHA-256 are stable; an identical replay is accepted
  and a changed report with the same ID is rejected. The archive rejects
  publishable or owner-approved performance flags. It is a local research
  artifact, not the future paper decision/order/fill database ledger.
- `stock_pipeline.p4.paper_risk` has explicit, versioned limits for order size,
  symbol/sector/gross exposure, daily loss, Gold/model age, kill switch and
  manual approval. It can turn a directional research decision into
  `NO_SIGNAL` with an audit reason. No limit has an implicit default or an
  approved production value.
- `stock_pipeline.p4.paper_rehearsal` runs the same `decide` function used by
  research replay through that risk gate, then serializes decision and risk
  events. `0004_p4_rehearsal_ledger.sql` and
  `stock_pipeline.p4.rehearsal_ledger` provide separate create-only runs and
  ordered, idempotent, hash-chained events. The schema accepts only
  research-only rehearsal events; no broker order or published-signal type
  exists. A seal event closes the run. An interrupted decision/risk pair can
  be replayed without rewriting the first event.

The fixture rule values in unit tests are examples only. The owner approved
paper-rehearsal cost and risk values in
[decision P4-OWNER-2026-12-05-01](p4-owner-policy-proposal.md); these values
are not a strategy or paper-pilot approval. The rehearsal writer only writes
to its explicitly called PostgreSQL tables; no signal publication, broker
order, scheduled job or funded paper account is connected to this package.

## Validation

The P4 unit modules passed in the project market-price Docker image:
47 tests on 2026-12-05. Cases cover BUY/SELL/HOLD/NO_SIGNAL, lineage,
cutoff and next-open timing, action and indicator warmup, cost arithmetic,
known-volume sizing, calendar/universe checks, no-save P3 adapter, risk
blocks, deterministic replay and create-only archiving. A disposable
PostgreSQL 15 container passed migration apply/rollback/reapply and
create/replay/seal/tamper checks for the rehearsal ledger. CI runs the same
database drill. These checks prove the fixture engine and storage behavior,
not strategy quality or a multiweek paper pilot.

Owner-approved rehearsal values are machine-readable and locked by
`stock_pipeline.p4.owner_policy`. The research-only cost sensitivity runner
replays half, base and double friction without promoting a strategy. The
[2026-12-05 acceptance audit](p4-acceptance-2026-12-05.md) records the current
NO-GO and its exact dependencies.

## Acceptance evidence matrix

| Gate | Status | Evidence still required |
| --- | --- | --- |
| Versioned rules, lineage and fail-closed decisions | Engineering implemented | Real Gold/forecast runtime smoke after integrated P2/P3 baseline. |
| No-lookahead, costed, deterministic replay | Fixture implemented; rehearsal cost values approved | Observed friction evidence, action/delisting/universe accounting, benchmark and independent review. |
| Paper risk and audit trail | Owner approved rehearsal values; isolated ledger implemented | Independent review, deployment controls, manual override and recovery drill on the accepted runtime. |
| P3 prerequisite | Closed | 30 timely action-verified sessions, model beating baseline in all five folds, prospective confirmation and remaining owner/reviewer gates. |
| P4 strategy and paper acceptance | Closed | Frozen evaluation, sensitivity and market-regime evidence, then the agreed 8–12 week paper window and go/no-go record. |

## Next implementation and release work

The [holding-accounting review](p4-holding-accounting.md) now specifies and
exercises split quantity changes, dividend receivables and payments, fractional
entitlement, and explicit delisting settlement. The command
`scripts/p4_account_holding.py` writes a source-fingerprinted research report
once. This holding reference is available for accounting review while the
performance-grade paper account specification remains pending. The owner
approved holding-reference accounting for research under
`P4-OWNER-2026-12-06-02`. Exact-session comparison is available through
`--strategy-report`, with Gold lineage and equal starting equity checks.

The cost-sensitivity runner also reports marked equity for each session,
maximum drawdown, total return, zero-risk-free Sharpe, annualized volatility
and paid commissions. It compares the strategy with cash and an explicit
frictionless buy-and-hold price reference beginning at the first eligible
open. A paired circular five-session block bootstrap describes mean daily
log excess return with a fixed seed. Windows shorter than ten observations
report insufficient samples and omit the interval.
The reference does not include an investable benchmark's approved friction
and corporate-action accounting. Benchmark approval remains pending in the
owner record. These metrics are available for fixture and research evaluation
while the prospective data and paper window accrue.

1. Resolve the open P2/P3 branch chain, then run merged CI and a Gold-to-
   forecast smoke. Continue collecting new timely, action-verified sessions
   until the approved P3 gate and prospective model criteria pass.
2. Validate the read-only adapter against a newly observed, complete Gold and
   action window when it exists. Add an explicit readiness record before
   invoking the rehearsal on real forecasts. Do not emit model-driven BUY/SELL
   before the P3 gate.
3. Obtain independent review and the remaining decisions for split/dividend,
   delisting accounting, benchmark and strategy thresholds. The owner-approved
   rehearsal values are in the
   [P4 policy record](p4-owner-policy-proposal.md). Rework the replay for those assumptions,
   a point-in-time universe and portfolio accounting before any performance
   claim. The current future-bar action filter is conservative, but is not a
   substitute for corporate-action accounting.
4. Approve paper account roles and policy values, then exercise the
   rehearsal ledger and risk gate in the accepted runtime. Add an explicit
   paper-state transition, hypothetical order/fill posting and operator
   recovery/override drill only after that decision. Keep the legacy signal
   DAG/publisher off. The rehearsal ledger does not itself open paper mode.
5. Run sealed, out-of-sample evaluation and the agreed paper window only
   after both P3 and P4 gates permit them. Rebase this branch on the accepted
   integrated baseline and rerun the full checks before merge.

No P4 release or paper-pilot go decision is claimed by this slice.
