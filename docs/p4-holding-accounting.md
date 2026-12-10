# Holding accounting for P4 review

Status on 2026-12-06 is owner approved for the research benchmark under
decision `P4-OWNER-2026-12-06-02`. The machine-readable decision is recorded
under `holding_reference_accounting` in `p4_owner_policy.json`.

The new `stock_pipeline.p4.holding_accounting.account_holding` values one
frozen long-only holding against raw Gold prices and explicit action records.
It takes an initial balance and timestamp, preserving the Gold event and quality
run for each valuation. Its output contains action entries, cash, share quantity,
dividend receivables and marked equity for every session.

| Event | Accounting behavior |
| --- | --- |
| Split | Multiply share quantity by the supplied positive ratio. Keep fractional entitlement in the holding reference. Fractional liquidation and cash-in-lieu require actual settlement evidence before applying the same method to an executable account. |
| Dividend entitlement | Record shares held at the effective timestamp times the supplied per-share amount as a receivable. The source must give a payment timestamp. |
| Dividend payment | Move the receivable to cash only when payment_observed_at and payment_source_reference confirm actual payment. A scheduled payment date alone leaves it as a receivable. The transfer preserves equity. |
| Delisting | Require an explicit per-share final settlement. Zero is valid when explicitly supplied. An unknown settlement blocks valuation. |
| Missing or ambiguous evidence | Block when an effective action was observed after valuation, IDs repeat, effective times collide, or an event falls outside the valuation window. |

Each action needs a source reference, an effective timestamp and the timestamp
at which the record was observed. Same-time split and dividend records require
a reviewed source ordering before this input contract can accept them.
The input holding already includes its opening acquisition costs. The module
values that frozen holding and its entitlements. Trading, withholding, FX,
fees, universe changes and broker rounding require the account specification
and observed evidence before integrating a performance-grade paper account.

Use the CLI with an explicit JSON input and a new report path.

```bash
PYTHONPATH=packages/pipeline/src python scripts/p4_account_holding.py \
  --input /path/to/holding-input.json --report /path/to/new-report.json
```

The input schema is `p4-holding-input-v1` with `initial_source_reference`,
`initial_at`, `initial_cash`, `initial_shares`, `bars` and `actions`.
Bars use the existing `GoldBar` fields. Actions use `HoldingAction` fields.
All timestamps include a timezone. The CLI writes the input SHA-256 and
accounting result fingerprint to a create-only report.

Pass `--strategy-report <evaluation.json>` to compare with a replay evaluation.
The comparison requires the same ticker, sessions, Gold event IDs, quality run
IDs and starting equity. The report stores the strategy report hash.

The owner approved entitlement and fractional handling for the research reference.
Independent review and actual corporate-action, settlement, sector, universe
and friction data are required for performance-grade accounting. Strategy thresholds and the
12-week paper decision remain separate items in the P4 owner record.
