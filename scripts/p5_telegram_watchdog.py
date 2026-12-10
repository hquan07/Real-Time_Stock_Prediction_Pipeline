"""Deliver P2/P5 operational alert changes to the configured Telegram chat."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from scripts.p3_telegram_watchdog import notify_transition, send_telegram
from scripts.p5_backup_capacity import check_status, write_status


HEALTH_SCHEMA = "p5-telegram-watchdog-health-v1"


def operations_alerts(url: str, token_file: Path) -> list[str]:
    try:
        token = token_file.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError("Missing dashboard token")
        request = Request(url, headers={"Authorization": "Bearer " + token})
        with urlopen(request, timeout=10) as response:
            payload = json.load(response)
        alerts = payload["alerts"]
        if not isinstance(alerts, list):
            raise ValueError("Invalid operations response")
        result = []
        for item in alerts:
            code = item["code"]
            if not isinstance(code, str) or not isinstance(item["severity"], str):
                raise ValueError("Invalid operations alert")
            if item["severity"] == "critical" or code == "api_metrics_unavailable":
                result.append(code)
        return result
    except Exception:
        # URL errors may contain Authorization context. Expose only a fixed code.
        return ["p5_operations_unavailable"]


def current_alerts(url: str, token_file: Path, capacity_file: Path,
                   *, now: datetime, p2_status_file: Path | None = None) -> list[str]:
    capacity = check_status(capacity_file, now=now)
    p2_alerts = p2_backup_alerts(p2_status_file, now=now) if p2_status_file else []
    return sorted(set(operations_alerts(url, token_file) + capacity["alerts"] + p2_alerts))


def p2_backup_alerts(path: Path, *, now: datetime) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.fromisoformat(payload["checked_at"])
        if (payload.get("schema") != "p2-coordinated-backup-v1"
                or payload.get("status") != "verified" or stamp.tzinfo is None
                or not timedelta(0) <= now - stamp <= timedelta(hours=14)):
            raise ValueError("P2 backup status invalid")
        return []
    except (OSError, ValueError, KeyError, TypeError):
        return ["p2_backup_unverified"]


def health(path: Path, *, now: datetime) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.fromisoformat(payload["checked_at"])
        if (payload.get("schema") != HEALTH_SCHEMA or stamp.tzinfo is None
                or not timedelta(0) <= now - stamp <= timedelta(minutes=10)
                or payload.get("status") not in {"delivered", "unchanged"}):
            raise ValueError("Telegram watchdog is stale or failed")
        return {"status": "ok"}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "alert", "code": "p5_telegram_watchdog_unhealthy"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operations-url")
    parser.add_argument("--dashboard-token-file", type=Path)
    parser.add_argument("--bot-token-file", type=Path)
    parser.add_argument("--chat-id")
    parser.add_argument("--capacity-file", type=Path)
    parser.add_argument("--p2-backup-status-file", type=Path)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--health-file", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--check-health", action="store_true")
    args = parser.parse_args()
    if args.check_health:
        report = health(args.health_file, now=datetime.now(timezone.utc))
        print(json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "ok" else 2
    if (not all((args.operations_url, args.dashboard_token_file,
                 args.bot_token_file, args.chat_id, args.capacity_file,
                 args.p2_backup_status_file, args.state_file))
            or args.interval_seconds < 30):
        parser.error("operations, token, chat, capacity and state arguments are required")
    while True:
        now = datetime.now(timezone.utc)
        alerts = current_alerts(args.operations_url, args.dashboard_token_file,
                                args.capacity_file, now=now,
                                p2_status_file=args.p2_backup_status_file)
        try:
            outcome = notify_transition(
                {"alerts": alerts}, args.state_file,
                label="P2/P5 OPS",
                sender=lambda message: send_telegram(
                    args.bot_token_file.read_text(encoding="utf-8").strip(),
                    args.chat_id, message),
            )
        except Exception as error:
            outcome = "delivery_failed"
            print(json.dumps({"status": outcome, "error_type": type(error).__name__}),
                  flush=True)
        else:
            print(json.dumps({"status": outcome, "alerts": alerts}), flush=True)
        write_status(args.health_file, {
            "schema": HEALTH_SCHEMA, "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": outcome, "alerts": alerts,
        })
        if args.once:
            return 0 if outcome != "delivery_failed" else 2
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
