# P3–P5 work prepared while release gates remain closed

Checked 2026-12-07. This is an implementation and review inventory, not a
P3/P4/P5 acceptance record.

| Workstream | Ready to review now | Evidence still required |
| --- | --- | --- |
| P3 data | EOD collector, mutable health report, immutable action/Gold manifests and healthy hourly same-host backup with checksum and restore receipt. Telegram notifier is running; a synthetic alert and recovery were acknowledged and the owner confirmed receipt on 2026-12-07. | Continue fresh XNYS sessions and name on-call ownership before pilot. Machine-loss recovery is outside the owner-selected backup scope. |
| P3 candidate | Feature/target audit and fixed candidate protocol in [the P3 protocol](p3-candidate-protocol-20261207.md). Inference now rejects nonfinite as-of features. | Enough contiguous clean sessions for five folds after the rolling 30-session sealed holdout, a model below the best baseline in all folds, a later 30-target prospective window and independent model review. |
| P4 accounting | Owner-approved research holding accounting already handles split quantity, fractional entitlement, dividend receivable/payment and explicit delisting settlement; lineage comparison to strategy replay is implemented. | Independent accounting reviewer, real action/settlement evidence, sector and universe mapping, observed friction, after-cost decision threshold and operator recovery drill. Fixture replay remains research-only. |
| P5 recovery | PostgreSQL isolated restore and dashboard failure drills are implemented; P3 evidence now has a separate same-host copy and hourly read-back drill. A later isolated P2 Kafka/checkpoint replay passed; P2/P5 operations and backup-capacity Telegram routing are running. | Reconcile all components in one repeatable synchronized restore, including eligible model/registry and P4 paper ledger. Record host-loss exclusion, name on-call, confirm Telegram receipt, complete owner UAT and independent pilot review. No pilot activation before P3/P4 gates. |

Reviewers should record their identity, exact code/image SHA, input and report
hashes, findings, disposition and date in a separate signed review record.
Until then, a passing fixture or CI run is engineering evidence only.
The review handoffs are [P4 accounting and benchmark](p4-independent-review-package.md)
and [P5 full recovery and UAT](p5-full-dr-uat-plan.md).

Update 2026-12-08: the [scoped P5 recovery drill](p5-component-recovery-drill-20261208.md)
passed for PostgreSQL, P3 evidence, P2 checkpoint file copy and the private
dashboard. It is not a Kafka replay, model/registry restore or full-system
RPO/RTO result; the remaining items in the table still apply.

Update 2026-12-09: the [P2 Kafka/checkpoint drill](p2-kafka-checkpoint-recovery-20261209.md)
passed on an isolated broker/Spark stack. The [P4 reviewer handoff](p4-review-readiness-20261209.md)
and [P5 technical UAT rehearsal](p5-uat-rehearsal-20261209.md) now pin the
remaining human and data decisions; neither is an acceptance sign-off.

Update 2026-12-10: [automated P2 quiet-point bundles](p2-coordinated-backup-20261210.md)
and a second isolated Kafka/checkpoint/DB restore passed. The remaining P5
recovery work is model/registry plus paper-ledger reconciliation in one pinned
run, acceptable RPO/RTO, owner UAT and independent review.
