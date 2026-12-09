# P5 owner UAT rehearsal — 2026-12-09

**Result: read-only technical smoke passed; owner UAT and independent review
remain pending.** The live dashboard was queried only through its loopback API
using the existing locally stored access token. No holding, alert, identity,
model, paper ledger or production configuration was changed.

| Check | Observed result |
| --- | --- |
| `/health/ready` | HTTP 200. |
| Anonymous `/session` | HTTP 401. |
| Authenticated `/session` | HTTP 200; token value was not logged. |
| `/stock/AAPL?period=1M` | HTTP 200, state `ready`, tier `gold`. |
| `/predictions/AAPL` | HTTP 200, state `blocked` while P3/P4 release gates remain closed. |
| `/alerts` and `/operations` | HTTP 200; the only operations alert was the expected `model_release_pending` warning. |

The isolated [P5 dependency drill](p5-component-recovery-drill-20261208.md)
already checked revocation, rate limiting, persistent alert behavior, failure
states and Redis/PostgreSQL recovery on disposable identities. This live smoke
does not replace a human review of mobile layout, clarity of stale/empty/error
states, alert create/pause/trigger workflow, or a signed owner decision.
Model-driven signals and paper ledger UAT require accepted P3/P4 artifacts.

For the final owner session, pin the exact image SHA, test account and browser;
record each action and result, screenshot or trace, issue disposition and
owner/reviewer identities. Keep the model blocked until P3/P4 release evidence
is approved. Go/no-go stays closed.
