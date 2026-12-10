# P4 acceptance audit — 2026-12-05

**Decision: NO-GO for P4 completion and paper-pilot release.** The code is an
isolated, research-only rehearsal. Passing tests is not evidence of strategy
quality, prospective model validity or a 12-week paper run.

| Gate | Evidence inspected | Result |
| --- | --- | --- |
| P4 engineering checks | 47 focused P4 tests in the project market-price image; PostgreSQL 15 migration apply/rollback/reapply and rehearsal create/replay/seal/tamper drill passed locally. | Implemented for fixtures and isolated storage. |
| Owner assumptions | Repository owner approved `P4-OWNER-2026-12-05-01`; versioned values are in `p4_owner_policy.json`. Publisher, broker orders and paper pilot remain disabled. | Rehearsal assumptions approved. |
| P3 data/model prerequisite | Read-only audit of the frozen 2026-11-27 manifest/evaluation with the available action snapshots returned `NO_POINT_IN_TIME_WINDOW`, `NO_VERIFIED_CORPORATE_ACTION_WINDOW`, `NO_VERIFIED_DEVELOPMENT_EVALUATION` and `NO_MODEL_BEATS_BASELINE_IN_ALL_FOLDS`. Both candidates remain at 0/5 folds beating the best baseline in that evaluation. | Closed. This historical audit cannot establish the readiness of future collected sessions. |
| Integrated baseline | PR #5/#6 (P2), #7/#8 (P3), #9 (P4 preflight) and draft #10 (P4) were open when checked. | Not integrated. |
| Strategy evaluation | No accepted P3 champion, action/delisting accounting specification, frozen universe/regime comparison, reviewed benchmark or approved numeric after-cost improvement threshold. Cost sensitivity can run only on explicit research inputs. | Not accepted. |
| Paper operations | No independent reviewer record, authorized operator roles, monitored paper deployment, runtime recovery/override drill or 12 weeks of sealed paper observations. | Not started. |

The P3 audit was run read-only against the ignored local frozen artifacts in
`backups/`. The only action snapshot found in that checkout was for
2026-12-01. New timely sessions must be collected and audited prospectively;
the old manifest must not be relabeled as point-in-time evidence.

## Required sequence to close P4

1. Integrate the P2/P3 PR chain after its own review and gates, then rebase P4
   on the accepted baseline and run merged CI plus Gold-to-forecast smoke.
2. Collect and audit the approved P3 minimum of 30 consecutive timely,
   action-verified sessions per symbol. Freeze a candidate that beats the best
   baseline in all five purged folds and passes prospective confirmation and
   the remaining P3 owner/reviewer conditions.
3. Obtain independent P4 review and approve action/delisting accounting,
   sector mapping, observed friction, benchmark and strategy selection
   threshold. Re-run cost and latency sensitivity against sealed data.
4. Exercise operator controls, override and recovery in a monitored paper
   environment. Run at least 12 weeks of paper observations with replay parity
   and incident records, then issue an explicit product/risk go/no-go decision.

No step above can be replaced by a fixture pass, a backfill timestamp or an
early merge of the draft PR.
