# P4 preflight — EOD signal, backtest and paper-risk boundary

Updated: 2026-12-02. Branch: `upr/p4-preflight`, based on P3 commit
`d7014cb2` while P3 PR #8 is draft. Scope: internal EOD research and paper
simulation; no broker orders or public investment recommendations.

## Decision and dependency status

**GO for contract design and a deterministic, offline engine using synthetic
fixtures. NO-GO for model-driven signal activation, performance claims and
paper-pilot release.** P4 implementation may be developed in a stacked branch
while P3 evidence accrues, but the P4 release gate stays closed. Do not treat
this engineering go-ahead as acceptance of P3 or P4.

| Dependency | Observed evidence | P4 consequence |
| --- | --- | --- |
| Integrated branch baseline | PR #5 and draft #6 contain P2; PR #7 and draft #8 contain P3. `main` still ends after P1. P3 is based on P1 Gold and is not integrated with P2. | Review and combine P2/P3, then run merged CI and a Gold-to-forecast smoke before P4 is integrated. The authorized pure research slice is developed on `upr/p4-signal-backtest`, stacked on this preflight branch; it does not release P4. |
| P3 model gate | Frozen 2026-11-27 manifest: ten symbols have a point-in-time suffix of zero, no verified action window, no verified development evaluation and no model beating the best baseline across all five folds. Audit codes: `NO_POINT_IN_TIME_WINDOW`, `NO_VERIFIED_CORPORATE_ACTION_WINDOW`, `NO_VERIFIED_DEVELOPMENT_EVALUATION`, `NO_MODEL_BEATS_BASELINE_IN_ALL_FOLDS`. | Use typed fixture forecasts to build the pure engine; produce no real BUY/SELL decision or strategy score from the current candidates. |
| Current Gold | The 2026-11-30 replay arrived after its next open. On 2026-12-02, the 2026-12-01 session was published before the next open: quality passed 10/10, Gold and stream each have ten rows, and a matched action snapshot was saved for all ten symbols at 06:14 UTC (zero action symbols). The monitor recovered from `eod_session_stale` to healthy. This is the first observed timely session, pending a later session for the P3 window audit. | Continue consecutive timely EOD collection and action capture. One session does not satisfy the 30-session P3 gate; historical retrieval timestamps cannot be rewritten into point-in-time evidence. |
| EOD orchestration | P2 defines a daily Airflow EOD DAG at 01:00 UTC and a manual backfill DAG, both paused on creation. No project Airflow container was running at this preflight check; the 2026-12-01 run was a targeted manual invocation. The P2 DAG does not capture the P3 action snapshot. | Deploy and verify the DAG schedule, then add a timed action-capture step or an equivalent operator runbook with failure alerts before relying on uninterrupted P3 evidence collection. |
| P3 inference | `run_inference(..., save_predictions=False)` requires an approved champion and returns model/data/code/Gold lineage. Persisting predictions is closed. Calibration reports bias only; uncertainty is not validated. | Define forecast and decision as separate contracts. Confidence and interval fields are nullable until calibration has release evidence. |
| Existing signal path | The legacy signal CLI raises before writing. The DAG definition has no schedule and starts paused on creation; its deployed pause state was not checked. The old `publish_signals.py` can still read `public.signals` if the CloudVault flag is enabled. | Verify deployed pause/flag state before runtime work and keep legacy publishing disabled. P4 needs a new versioned decision/paper ledger and explicit release controls, not a restart of the old DAG. |

The P3 gate audit uses `scripts/p3_gate_audit.py` with the frozen manifest and
evaluation in ignored `backups/`. From the checkout holding those local
artifacts, reproduce it with:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  --volume "$PWD/backups:/out:ro" stock-p3-ml:dev \
  python scripts/p3_gate_audit.py \
  --manifest /out/p3-research-manifest-20261127.json \
  --evaluation /out/p3-development-evaluation-20261127.json
```

Exit 2 and the four listed blockers were observed on 2026-12-02. PR CI
success proves repository checks, not a valid strategy or a live EOD
collection schedule.

## P4 version-one contracts to implement

1. **Forecast input:** one completed XNYS `as_of_session`, explicit
   `availability_cutoff`, target session/horizon, ticker, predicted price
   return, model version, feature contract, dataset fingerprint, code SHA,
   Gold event/quality IDs and a creation timestamp. Keep `uncertainty` and
   `uncertainty_validated` separate; an unavailable interval is null. Forecast
   creation must precede the decision and the target session.
2. **Decision output:** one versioned rule with `BUY`, `SELL`, `HOLD` or
   `NO_SIGNAL`, `signal_time`, data cutoff, forecast lineage and a machine
   readable reason. `HOLD` means valid inputs and an explicit no-trade rule
   result. Missing champion, stale/incomplete Gold, unverified action window,
   no eligible next session, failed risk check or missing required feature yields
   `NO_SIGNAL`. A numeric confidence must come from validated calibration.
3. **Simulation events:** immutable run ID and ordered decision, hypothetical
   order, fill, fee, cash and position events. Each decision uses only data
   available by its cutoff. The earliest allowed EOD fill is the following
   eligible session; same-session close fills are forbidden for an after-close
   forecast. A deterministic replay must produce the same events and report.
4. **Data and benchmark:** consume passed P1 YFinance daily Gold with frozen
   universe and action snapshots. The approved P3 target is an unadjusted
   *price* return with action-affected windows excluded. Do not label a raw
   price-only buy-and-hold comparison as total return. Decide split/dividend
   cash and share accounting, delisting and universe membership before a
   portfolio-performance claim.
5. **Storage and publication:** design a new P4 ledger or migration with
   decision/rule/data/model versions, idempotency key, status and audit
   history. `public.signals` currently lacks the required cutoff/rule/NO_SIGNAL
   contract. Keep research, paper and publish states distinct; no automatic
   transition from a backtest result to a published signal.

## Owner decisions required before strategy evaluation

The product/risk owner and an independent reviewer must sign a versioned P4
assumption record before a backtest is used to select a strategy. Record exact
values and rationale for:

| Decision | Required contents |
| --- | --- |
| Decision and execution clock | EOD availability deadline, next-session fill rule, delay and handling of closed/half-day sessions. |
| Portfolio accounting | Initial capital, cash, lot sizing, split/dividend policy, delisting, and universe membership at each historical date. |
| Friction | Commission, spread/slippage, liquidity/volume cap and sensitivity ranges; compare against a price-basis-compatible benchmark. |
| Decision and risk | BUY/SELL/HOLD thresholds, position/sector exposure, order size, daily loss limit, kill switch, model age/stale-data limits and manual override roles. |
| Evaluation | Frozen periods, baseline signals, regimes, bootstrap method, minimum improvement after costs, independent review and paper duration (roadmap: at least 8–12 weeks unless a prior owner decision changes it). |

These are pending decision fields, not implicit zero-cost or unlimited-risk
defaults. The P3 owner policy also leaves prospective RMSE, alert limits and
holdout release pending. P4 cannot approve those P3 decisions by itself.

## Implementation sequence and acceptance

1. Freeze the integrated P2/P3 baseline and verify Gold availability,
   action lineage, model registry state and the legacy publication flags.
2. Add pure contracts, indicator calculations and signal rules. Use synthetic
   forecast fixtures, including null uncertainty and every `NO_SIGNAL`
   reason. Test symbol isolation, warmup and market calendar boundaries.
3. Add an event-driven, create-only backtest ledger using the same decision
   function as paper mode. Test no-lookahead, next-session fills, costs,
   liquidity limits, splits/dividends, duplicate runs and replay parity.
4. Add paper risk controls and audit events. Exercise kill switch, stale-data
   block, maximum exposure, manual approval and rollback before any schedule
   or publisher is enabled.
5. Evaluate only after the P3 model/data gate and P4 owner assumptions pass.
   Seal input versions and output a reproducible report with baseline and
   cost/latency sensitivity. Run the agreed paper window before P4 closure.

The implementation branch is `upr/p4-signal-backtest`, stacked on this
preflight branch at the user's request. It now contains the fixture-driven
research engine, a read-only P3 bridge and an isolated rehearsal risk/ledger
path. The P3 and P4 release gates remain closed; no model-driven signal or
paper pilot is activated. Before integration, reconcile the P2/P3 PR chain,
rebase on the accepted baseline and rerun CI and the Gold-to-forecast smoke.
