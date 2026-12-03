# P4 paper-rehearsal assumption proposal

Status: **proposed, not approved**. Prepared 2026-12-03 for product/risk owner
and independent reviewer. Applies only to a virtual USD research account. It
does not authorize public investment recommendations, broker orders, model
promotion, a live signal feed or a P4 release.

| Decision | Proposed value for a controlled paper rehearsal |
| --- | --- |
| Universe and data | Freeze the P3 ten-symbol YFinance EOD universe and its point-in-time Gold/action lineage. Reject missing or late sessions; do not retroactively label backfill as timely. |
| Clock and fill | Decide only after quality-approved Gold and action snapshot are available; hypothetical fill at the next eligible XNYS open. Use the exchange calendar for holidays and half-days. Reject a decision at or after that open. |
| Price basis and actions | Raw price return only. Exclude any 34-bar indicator window containing an observed split/dividend; do not claim total return. A performance-grade portfolio needs an approved split/dividend, delisting and universe-membership accounting specification first. |
| Virtual capital | USD 100,000 initial cash; long-only, no leverage or short sale. This amount is a simulation scale, not a funding recommendation. |
| Order and exposure | At most 1% of starting equity per hypothetical order, 5% per symbol, 20% per sector and 50% gross exposure; one-share lots. These are proposed test guardrails, not validated optimums. |
| Friction and liquidity | 10 bps commission and 10 bps slippage per side as a **test scenario**; rerun at half and double those values. Limit size to 1% of the previous completed session's volume. Replace the numbers with observed broker/market evidence before strategy selection. |
| Risk stop | Block new hypothetical orders after a 2% loss from the paper day's starting equity. Kill switch defaults on until an authorized operator starts a named run. Block stale Gold beyond 12 hours and model approval older than 7 calendar days; review these limits against the observed EOD schedule. |
| Manual approval and audit | Require a named approval record before each directional paper decision; record decision, risk result, hypothetical order/fill, override, incident and seal in the separate rehearsal ledger. An override can only block or reduce risk until roles and recovery procedures are approved. |
| Evaluation | Freeze data/model/rule/risk versions before evaluation. Report a price-basis-compatible buy-and-hold comparison, zero-return and other agreed baseline signals, costs, regimes, bootstrap uncertainty and missing observations. Treat every result as hypothetical. No hard strategy promotion threshold is proposed yet. |
| Paper acceptance | After P3 and the assumption record are approved, run at least 12 weeks of paper observations, replay each day from the sealed input and require exact event parity or a documented deviation. Independent review and a product/risk go/no-go record are required before P4 closure. |

The numerical values above are deliberately explicit so they can be reviewed
and changed. They have not been validated for this universe or for a broker.
The [SEC discussion of hypothetical performance](https://www.sec.gov/files/rules/final/2020/ia-5653.pdf)
is a useful design reference for disclosing criteria, assumptions, risks and
limitations; it is not a claim that this internal project is regulated as an
investment adviser.

## Decision record to complete

- Product/risk owner, decision ID, date and approved changes to each row.
- Independent reviewer and review record.
- Sector mapping, delisting and corporate-action accounting specification.
- Observed commission, spread/slippage and fill/latency evidence for the pilot.
- Frozen evaluation periods, benchmark definitions and a numeric after-cost
  improvement threshold, if strategy selection is intended.
- Paper start/end dates and approval to move from isolated rehearsal to a
  monitored paper runtime. No transition is automatic.

Until these fields and the P3 gate are satisfied, P4 remains **NO-GO for
model-driven signals and paper-pilot release**.
