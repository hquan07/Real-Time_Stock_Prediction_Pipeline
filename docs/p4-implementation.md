# P4 implementation — first research slice

Updated: 2026-12-02. Branch: `upr/p4-signal-backtest`, stacked on
`upr/p4-preflight` (PR #9). This is an engineering slice, not P4 acceptance.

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
  `performance_claim_eligible=false`.

The fixture cost and rule values in unit tests are examples only. They are not
owner-approved trading assumptions. No database writes, signal publication,
broker order, scheduled job or paper account is connected to this package.

## Validation

The three focused P4 unit modules passed in the pinned project Docker image:
17 tests on 2026-12-02. Cases cover BUY/SELL/HOLD/NO_SIGNAL, missing lineage,
cutoff and next-open timing, action and indicator warmup, cost arithmetic,
cash/volume constraints and deterministic replay. This proves only the
fixture engine, not strategy quality or runtime integration.

## Next implementation and release work

1. Resolve the open P2/P3 branch chain, then run merged CI and a Gold-to-
   forecast smoke. Continue collecting new timely, action-verified sessions
   until the approved P3 gate and prospective model criteria pass.
2. Add an XNYS calendar verifier and a read-only adapter from approved Gold,
   action snapshots and approved forecast metadata. Validate session
   continuity and availability timestamps; reject stale, incomplete or
   ambiguous inputs. Do not emit model-driven BUY/SELL before the P3 gate.
3. Obtain the P4 owner/reviewer record for execution time, split/dividend and
   delisting accounting, friction sensitivity, risk limits, benchmark and
   evaluation thresholds. Rework the replay for those approved assumptions,
   a point-in-time universe and portfolio accounting before any performance
   claim. The current future-bar action filter is conservative, but is not a
   substitute for corporate-action accounting.
4. Add a versioned, create-only decision/order/fill ledger with idempotency,
   paper-state isolation, kill switch and manual approval. Exercise recovery,
   duplicate replay and rollback. Keep the legacy signal DAG/publisher off.
5. Run sealed, out-of-sample evaluation and the agreed paper window only
   after both P3 and P4 gates permit them. Rebase this branch on the accepted
   integrated baseline and rerun the full checks before merge.

No P4 release or paper-pilot go decision is claimed by this slice.
