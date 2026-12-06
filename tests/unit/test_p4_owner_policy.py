"""Owner approval records rehearsal values without activating P4 release."""

from decimal import Decimal

import pytest

from stock_pipeline.p4.owner_policy import load_owner_rehearsal_policy
from stock_pipeline.p4.owner_policy import load_holding_reference_policy


def test_approved_rehearsal_values_keep_release_closed():
    record, backtest, risk = load_owner_rehearsal_policy()
    assert record["decision_id"] == "P4-OWNER-2026-12-05-01"
    assert record["paper_pilot_enabled"] is False
    assert record["signal_publication_enabled"] is False
    assert backtest.initial_cash == Decimal("100000")
    assert backtest.order_notional == risk.max_order_notional == Decimal("1000")
    assert backtest.max_volume_fraction == Decimal("0.01")
    assert risk.max_daily_loss_fraction == Decimal("0.02")
    assert risk.manual_approval_required is True
    assert load_holding_reference_policy()["decision_id"] == "P4-OWNER-2026-12-06-02"


def test_policy_loader_rejects_releasing_the_pilot(monkeypatch, tmp_path):
    import json
    from stock_pipeline.p4 import owner_policy

    record, _, _ = load_owner_rehearsal_policy()
    record["paper_pilot_enabled"] = True
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(owner_policy, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="cannot open a release gate"):
        load_owner_rehearsal_policy()
    record["paper_pilot_enabled"] = False
    record["friction_and_size"]["commission_bps"] = "0"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="changed without review"):
        load_owner_rehearsal_policy()
