"""P4 archive is idempotent and never accepts publishable reports."""

from copy import deepcopy

import pytest

from stock_pipeline.p4.contracts import CONTRACT_VERSION
from stock_pipeline.p4.research_ledger import archive_research_report


def _report():
    return {
        "schema": CONTRACT_VERSION,
        "run_id": "p4-research-" + "a" * 24,
        "ticker": "AAA", "research_only": True,
        "performance_claim_eligible": False,
        "cost_assumptions_approved": False,
        "events": [{"state": "HOLD", "reason_code": "valid_no_trade_rule"}],
        "final_cash": "1000", "final_shares": "0",
        "final_equity_at_last_close": "1000",
    }


def test_archive_creates_once_and_replay_is_byte_identical(tmp_path):
    report = _report()
    first = archive_research_report(directory=tmp_path, report=report)
    second = archive_research_report(directory=tmp_path, report=deepcopy(report))
    assert first["status"] == "created"
    assert second["status"] == "replayed"
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / f"{report['run_id']}.json").is_file()
    assert len(list(tmp_path.iterdir())) == 1


def test_archive_rejects_changed_same_run_and_publishable_flags(tmp_path):
    report = _report()
    archive_research_report(directory=tmp_path, report=report)
    changed = deepcopy(report)
    changed["final_cash"] = "999"
    with pytest.raises(ValueError, match="different content"):
        archive_research_report(directory=tmp_path, report=changed)
    assert len(list(tmp_path.iterdir())) == 1
    for key, value in (
        ("research_only", False),
        ("performance_claim_eligible", True),
        ("cost_assumptions_approved", True),
        ("schema", "unknown"),
    ):
        blocked = deepcopy(report)
        blocked[key] = value
        with pytest.raises(ValueError, match="research-only"):
            archive_research_report(directory=tmp_path, report=blocked)
