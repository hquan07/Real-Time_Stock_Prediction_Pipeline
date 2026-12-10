# P4 independent accounting and benchmark review package

Status 2026-12-07: prepared for a reviewer; **no independent review or P4
acceptance has occurred**. The research holding method was owner-approved as
`P4-OWNER-2026-12-06-02`, while trading/friction and strategy thresholds remain
open. See [holding accounting](p4-holding-accounting.md).

The [2026-12-09 review handoff](p4-review-readiness-20261209.md) pins the
current ten-symbol action/Gold evidence and records the missing as-of sector
map, observed friction and independent decision. It does not close this gate.

## Inputs the reviewer must receive

1. The exact `p4_owner_policy.json`, Git SHA and immutable Gold/action
   manifest fingerprints for the same symbol and session window.
2. Holding input and create-only report with initial cash/shares, acquisition
   source, every action's effective/observed/payment timestamps and source
   references. Unknown delisting settlement must stop valuation.
3. Strategy replay evaluation and the `p4-research-benchmark-comparison-v1`
   report. Compare identical sessions, event IDs, quality run IDs, ticker and
   starting equity. Retain both original report SHA-256 values.
4. A cost sensitivity report at half/base/double the approved **test** costs,
   plus actual commission/spread/fill evidence before any performance-grade
   claim. The current frictionless price reference is not an investable
   benchmark.

## Review decisions

| Check | Required disposition |
| --- | --- |
| Split, fractional shares, dividend receivable and payment | Confirm event ordering and source evidence; record an exception for any ambiguous same-time events or fractional settlement. |
| Delisting, missing bars and universe/sector mapping | Reject unknown settlement, missing valuation or unapproved membership changes. |
| Replay/ledger recovery | On an isolated paper stack, interrupt and resume a run, replay sealed input and compare event IDs, sequence, balances and final seal. Preserve incident evidence. |
| Benchmark and costs | Approve the accounting basis, observed friction method, exact comparator and a numeric after-cost threshold before any strategy selection. |
| Reviewer sign-off | Record reviewer identity distinct from the implementer, code/input/output hashes, findings, date and pass/fail decision. |

No model-driven paper run starts from this package alone. It still requires an
eligible P3 model, observed data, the approved 12-week paper period and the
product/risk go/no-go.
