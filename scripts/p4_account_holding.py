"""Evaluate an explicit holding/action fixture and archive its report once."""

import argparse
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path

from p3_capture_actions import write_once
from stock_pipeline.p4.contracts import GoldBar
from stock_pipeline.p4.holding_accounting import HoldingAction, account_holding
from stock_pipeline.p4.research_evaluation import compare_holding_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--strategy-report", type=Path,
                        help="Compare an existing replay evaluation with the exact same Gold window")
    args = parser.parse_args()
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema") != "p4-holding-input-v1" or not payload.get("initial_source_reference"):
        parser.error("Input needs p4-holding-input-v1 and initial_source_reference")
    bars = []
    for item in payload["bars"]:
        bars.append(GoldBar(
            **{key: value for key, value in item.items()
               if key not in {"session", "open_at", "available_at"}},
            session=date.fromisoformat(item["session"]),
            open_at=datetime.fromisoformat(item["open_at"]),
            available_at=datetime.fromisoformat(item["available_at"]),
        ))
    actions = []
    for item in payload["actions"]:
        actions.append(HoldingAction(
            **{key: value for key, value in item.items()
               if key not in {"effective_at", "observed_at", "payment_at", "payment_observed_at"}},
            effective_at=datetime.fromisoformat(item["effective_at"]),
            observed_at=datetime.fromisoformat(item["observed_at"]),
            payment_at=datetime.fromisoformat(item["payment_at"]) if item.get("payment_at") else None,
            payment_observed_at=datetime.fromisoformat(item["payment_observed_at"]) if item.get("payment_observed_at") else None,
        ))
    report = account_holding(
        bars=bars, actions=actions, initial_shares=payload["initial_shares"],
        initial_cash=payload["initial_cash"], initial_at=datetime.fromisoformat(payload["initial_at"]),
    )
    report["input_sha256"] = sha256(raw).hexdigest()
    report["initial_source_reference"] = payload["initial_source_reference"]
    if args.strategy_report:
        strategy_raw = args.strategy_report.read_bytes()
        report["comparison"] = compare_holding_benchmark(
            strategy=json.loads(strategy_raw), holding=report,
        )
        report["strategy_report_sha256"] = sha256(strategy_raw).hexdigest()
    write_once(args.report, report)
    print(json.dumps({"report": str(args.report), "marks": len(report["marks"]),
                      "research_only": True}, sort_keys=True))


if __name__ == "__main__":
    main()
