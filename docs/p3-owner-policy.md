# P3 owner policy — research EOD only

Status: **core research gates approved** by the repository owner in the
2026-12-02 conversation, decision `P3-OWNER-2026-12-02-01`. The machine-readable
record is [p3_owner_policy.json](../packages/pipeline/src/stock_pipeline/ml/p3_owner_policy.json).
This decision does not open a promotion gate or authorize signal publication.
Prospective RMSE limits, monitoring alert limits, holdout release and an
independent model-risk review remain pending.

## Corporate actions and target definition

The current YFinance ingestion uses raw OHLCV (`auto_adjust=False`) and does
not retain dividend or split fields (`actions=False`). The resulting
one-session log return is a **price return**, not a total return. YFinance's
history API can provide action fields and adjusted OHLC, but a later download
cannot establish what was available at an earlier decision time. See the
[YFinance history reference](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html).

**Approved rule:** keep raw price bars and collect a timestamped, versioned
split/dividend observation beside each new EOD session. Block model validation
where action coverage is missing or the action was recorded after the next
XNYS open. For a confirmed action, exclude the previous session's label into
the action date and feature rows from the action date through the next ten
sessions, matching the longest feature lookback. Preserve excluded counts and
source fingerprints in the evaluation. Do not rewrite frozen bars. Consider an
adjusted-price contract only as a new feature/target version with its own
point-in-time and parity evidence.

## Approved core numeric gates

| Gate | Approved minimum or pending item |
| --- | --- |
| Gold coverage | All ten selected symbols on every expected XNYS session; zero duplicate, invalid-availability or unresolved-action rows. |
| Availability | At least 30 consecutive new sessions per symbol, each quality-approved before the next XNYS open. |
| Development performance | Candidate return RMSE strictly below the best of zero-return, previous-close and moving-average baselines in each of five purged walk-forward folds. No tuning on the sealed holdout. |
| Prospective confirmation | A candidate frozen before at least 30 later labeled target sessions; compare its errors with the same baselines and record missing predictions and excluded action windows. Do not claim success from the current backfill. |
| Monitoring | Report feature missingness, PSI, prediction distribution and error after labels arrive. Numeric alert limits remain pending and cannot count as a release gate yet. |

The 30-session windows and five-fold rule are approved minimum research gates,
not evidence that a strategy is profitable. The current
Ridge and Random Forest candidates both fail the five-fold baseline gate.
Backtested results are hypothetical; the
[SEC discussion of hypothetical performance](https://www.sec.gov/files/rules/final/2020/ia-5653.pdf)
explains why they need clear limitations and should not be presented as live
results.

## Remaining owner/reviewer decisions

| Field | Required decision |
| --- | --- |
| Product/risk owner and decision ID | Approved: `P3-OWNER-2026-12-02-01` |
| Corporate-action mode and exclusion window | Approved: raw prices, exclude prior target and action through next ten feature sessions |
| Minimum Gold and point-in-time coverage | Approved: full universe, zero invalid rows, 30 contiguous new sessions |
| Development RMSE gate | Approved: below best baseline in each of five purged folds |
| Prospective numeric RMSE limit | Pending |
| Missingness, drift and model-age alert limits | Pending |
| Holdout release and independent reviewer | Pending |

Until the remaining fields have an approved record and new prospective data exists,
the correct P3 outcome is **no champion**.
