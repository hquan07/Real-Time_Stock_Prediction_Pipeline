# P3–P5 work prepared while release gates remain closed

Checked 2026-12-07. This is an implementation and review inventory, not a
P3/P4/P5 acceptance record.

| Workstream | Ready to review now | Evidence still required |
| --- | --- | --- |
| P3 data | EOD collector, mutable health report, immutable action/Gold manifests, local portable bundle, S3-compatible transfer and download/restore drill code. Telegram notifier is running; a synthetic alert and recovery were acknowledged and the owner confirmed receipt on 2026-12-07. | Continue fresh XNYS sessions; provision an external S3-compatible destination and client, then complete a real download/restore drill; route the remaining P2/P5 incidents and name on-call ownership before pilot. |
| P3 candidate | Feature/target audit and fixed candidate protocol in [the P3 protocol](p3-candidate-protocol-20261207.md). Inference now rejects nonfinite as-of features. | Enough contiguous clean sessions for five folds after the rolling 30-session sealed holdout, a model below the best baseline in all folds, a later 30-target prospective window and independent model review. |
| P4 accounting | Owner-approved research holding accounting already handles split quantity, fractional entitlement, dividend receivable/payment and explicit delisting settlement; lineage comparison to strategy replay is implemented. | Independent accounting reviewer, real action/settlement evidence, sector and universe mapping, observed friction, after-cost decision threshold and operator recovery drill. Fixture replay remains research-only. |
| P5 recovery | PostgreSQL isolated restore and dashboard failure drills are implemented; P3 evidence export has a read-back drill path. | Full off-host DB/checkpoint/model/registry/secrets restore in an isolated environment, measured RPO/RTO, named on-call, owner UAT and independent pilot review. No pilot activation before P3/P4 gates. |

Reviewers should record their identity, exact code/image SHA, input and report
hashes, findings, disposition and date in a separate signed review record.
Until then, a passing fixture or CI run is engineering evidence only.
The review handoffs are [P4 accounting and benchmark](p4-independent-review-package.md)
and [P5 full recovery and UAT](p5-full-dr-uat-plan.md).
