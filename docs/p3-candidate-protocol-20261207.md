# P3 candidate evaluation protocol — frozen before new sessions accrue

Status: protocol prepared on 2026-12-07 **before the 2026-12-07 XNYS session**
while the live timely Gold/action suffix is 1/30. This document does not
register, validate or promote a model. The
historical Ridge, Random Forest and nested shrinkage probes have already been
inspected; none is fresh confirmation evidence.

## Locked research question and inputs

- Scope: the ten-symbol YFinance XNYS EOD research universe, raw OHLCV, next
  session log price return, and `p3-price-only-features-v1` with exactly seven
  features. Keep the sealed holdout out of feature and label construction.
- Use only Gold rows with passed quality and availability before the next XNYS
  open. Use a frozen daily manifest and matching immutable action observations.
  Apply the owner-approved action exclusion before fitting or scoring.
- Preserve the existing historical 30-session sealed holdout; do not train on
  its rows. Daily collection manifests keep a rolling 30-session holdout and
  are evidence snapshots, not the future candidate's development input. The
  candidate's separate cohort starts on **2026-12-07**, the first XNYS session
  not yet observed when this protocol was registered. Freeze exactly the 42
  XNYS sessions through **2027-02-05** in a create-only manifest after that
  EOD is quality approved. Its fixed new holdout starts **2027-02-08** and
  includes 30 future sessions; no holdout rows are present in the development
  manifest. The script `p3_freeze_verified_development.py` enforces these
  dates and refuses an incomplete or premature snapshot.
- Require at least 30 consecutive timely Gold/action sessions per symbol, then
  require five purged date-aligned folds with at least 20 training and two
  validation rows per symbol in each fold. Ten action/lookback warmup sessions
  and one next-session label leave at most 31 verified development rows from
  the 42-session cohort. Thus this is the earliest possible five-fold test,
  assuming no missing session or excluded action window. If the frozen cohort
  fails coverage or fold planning, record `INSUFFICIENT_VERIFIED_FOLD_DATA`;
  do not slide this boundary after inspecting returns. A later fresh cohort
  would need a separately registered protocol before its labels are observed.

## Single preregistered candidate comparison

Run the existing fixed `ridge` and `random_forest` implementations; do not
change features, hyperparameters, folds or filtering after seeing these
verified fold results. Ridge uses standardized inputs and alpha 1.0. Random
Forest uses 100 trees, depth eight, minimum leaf three and seed 42. Compare
each model against the best zero-return, previous-close and five-day moving
average RMSE on the same eligible rows in **each** of the five folds.

If neither passes every fold, record `NO_ELIGIBLE_CANDIDATE` and stop. If one
passes, it may proceed to the existing candidate registry. If both pass,
choose the lower pooled development RMSE; an exact tie chooses Ridge. Preserve
both reports, manifest/action fingerprints, code SHA, exclusions and fold
boundaries. Do not use the historical nested shrinkage probe for selection.

The operator runs `p3_gate_audit.py` first, then
`p3_create_candidates.py --verified-only --actions-dir ...` for each locked
model on the same frozen manifest. Registry transition to `validated` still
needs tracking and evidence approval. Freeze the selected version's separate
30-new-target-session prospective protocol *before* any of those target
sessions open; missing forecasts and action exclusions stay visible. Release
the sealed holdout only after the candidate-specific owner decision and named
independent reviewer. No result in this document authorizes P4 signals.
