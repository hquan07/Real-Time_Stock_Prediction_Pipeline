# P4 accounting, universe and cost review handoff — 2026-12-09

**Disposition: engineering package prepared; independent P4 review remains
open.** This report does not approve a strategy, a paper pilot or an
investable benchmark.

## Pinned inputs

- Owner policy `P4-OWNER-2026-12-05-01` and research holding decision
  `P4-OWNER-2026-12-06-02`: policy file SHA-256
  `f9f5605f923dc00469660360f40d9b8002337d9f64ddae1da71dfcdcbc0e1948`.
- Latest frozen P3 action snapshot through 2026-12-08: SHA-256
  `e09f2f2a1e8616f86965f368f3386e0a6bfcb32f32f76a635c89f2b602bbe103`.
  It has one row for each of AAPL, AMZN, GOOGL, JPM, META, MSFT, NVDA, TSLA,
  V and WMT. The matching daily Gold manifest SHA-256 is
  `564aa8d1885a596f09ba78995cab445ca7547cf18f6b79ba51714f512813dc67`.
  The P3 collector currently reports 3/30 contiguous timely Gold/action
  sessions, so this is not a P4 evaluation window.

## Review matrix

| Area | Engineering evidence ready | Decision still required |
| --- | --- | --- |
| Corporate actions and holding reference | Approved research accounting changes split share quantity, retains fractional entitlement, records dividend receivable until observed payment and blocks unresolved delisting settlement. The create-only holding report and exact-session strategy/holding comparator have deterministic tests. | An independent reviewer must inspect real event timestamps, payout references, missing prices and the same-session comparator before accepting any performance result. |
| Universe and sector exposure | The ten-symbol P3 action snapshot matches the configured research universe. The risk policy caps sector exposure at 20% of equity in the rehearsal. | There is **no approved as-of sector classification or membership-change source** for these ten symbols. Do not derive sector exposure from current company metadata or treat a missing sector as zero. A versioned mapping must name the source, effective/observed time, each symbol's sector and the reviewer decision. Until then, sector-based paper decisions remain blocked. |
| Friction and benchmark | Owner-approved **test** levels are 5/5, 10/10 and 20/20 bps commission/slippage per side for half/base/double sensitivity. The cost replay already reports paid commissions, equity, drawdown and a price-basis-compatible research reference. | Actual commission, spread, fill price, latency and volume evidence is absent. The frictionless reference is not an investable benchmark; the numeric after-cost strategy threshold and comparator need product/risk approval. |
| Paper execution | The isolated risk gate, idempotent ledger, fixture replay and failure tests exist. Kill switch defaults on. | An eligible P3 model, approved sector map, observed costs, independent review and at least 12 weeks of sealed paper observations are still required. |

Reviewer record required before sign-off: reviewer identity distinct from the
implementer, code/image SHA, the exact input and output hashes, checked
sessions and symbols, each finding/disposition, and pass/fail date. The
[independent review package](p4-independent-review-package.md) contains the
full comparison and accounting checklist. No person has signed this handoff.
