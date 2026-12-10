# P3 owner policy — research EOD only

Status: **core research gates approved** by the repository owner in the
2026-12-02 conversation, decision `P3-OWNER-2026-12-02-01`. The machine-readable
record is [p3_owner_policy.json](../packages/pipeline/src/stock_pipeline/ml/p3_owner_policy.json).
This decision does not open a promotion gate or authorize signal publication.
The owner approved prospective RMSE and monitoring limits on 2026-12-06 under
decision `P3-OWNER-2026-12-06-01`. Holdout release and independent review remain
pending until there is an eligible candidate.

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
| Monitoring | Report feature missingness, PSI, model age, prediction distribution and error after labels arrive. See the approved limits below. |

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
| Prospective numeric RMSE limit | Approved under `P3-OWNER-2026-12-06-01` |
| Missingness, drift and model-age alert limits | Approved under `P3-OWNER-2026-12-06-01` |
| Holdout release and independent reviewer | Pending |

Until the remaining fields have an approved record and new prospective data exists,
the correct P3 outcome is **no champion**.

## Approved limits for prospective confirmation and monitoring

The first four limits are active in the machine-readable policy. The holdout
release procedure requires a separate decision for a specific candidate.

| Item | Limit or procedure | Measurement |
| --- | --- | --- |
| Prospective RMSE | Candidate RMSE must be strictly below `1.00 ×` the lowest baseline RMSE. | All three development baselines scored on the same eligible symbol and target rows from the 30 registered XNYS sessions. Every forecast must be captured before its target opens. |
| Feature missingness | Maximum `0.00` per feature. | Missing or nonfinite values among the observed Gold feature rows. |
| Feature drift | Alert when per-feature PSI exceeds `0.25`. | Compare with the candidate's development reference. An unavailable PSI is reported separately. |
| Model age | Alert after `60` calendar days. | Time from candidate creation to the observed snapshot. |
| Holdout release | Keep sealed until the owner records the specific model version and original holdout manifest fingerprint and names the independent reviewer. | Reviewer checks the frozen protocol, results, exclusions, and release decision before promotion. |

The prospective relative RMSE rule allows the limit to follow the observed
volatility of the registered window. The selected baseline and candidate share
the same rows. A missed forecast or a target session with no eligible labeled
rows leaves the 30-session confirmation incomplete.
