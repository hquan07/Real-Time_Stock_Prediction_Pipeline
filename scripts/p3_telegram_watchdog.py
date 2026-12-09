"""Notify an operator when the P3 evidence collector changes alert state."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts.p3_evidence_health import assess_status


def read_health(status_file: Path) -> dict:
    try:
        payload = json.loads(status_file.read_text(encoding="utf-8"))
        return assess_status(payload, now=datetime.now(timezone.utc),
                             evidence_root=status_file.parent)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "alert", "alerts": ["p3_status_missing_or_invalid"]}


def send_telegram(token: str, chat_id: str, message: str) -> None:
    if not token or not chat_id:
        raise ValueError("Telegram destination is not configured")
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=urlencode({"chat_id": chat_id, "text": message}).encode("utf-8"),
        method="POST",
    )
    # Do not surface HTTP exception text: it may contain the bot token in the URL.
    try:
        with urlopen(request, timeout=10) as response:
            result = json.load(response)
    except Exception as error:
        raise RuntimeError(f"Telegram delivery failed ({type(error).__name__})") from None
    if result.get("ok") is not True:
        raise RuntimeError("Telegram delivery was not acknowledged")


def write_state(path: Path, alerts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump({"alerts": alerts, "delivered_at": datetime.now(timezone.utc).isoformat()},
                  stream, sort_keys=True)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def notify_transition(report: dict, state_file: Path, *, sender,
                      label: str = "P3 EOD") -> str:
    alerts = sorted(set(report["alerts"]))
    try:
        previous = json.loads(state_file.read_text(encoding="utf-8"))["alerts"]
        if not isinstance(previous, list):
            raise ValueError("Invalid watchdog state")
    except FileNotFoundError:
        previous = []
    except (OSError, ValueError, TypeError, KeyError):
        code = "p3_watchdog_state_invalid" if label == "P3 EOD" else "watchdog_state_invalid"
        sender(f"{label} ALERT: {code}")
        write_state(state_file, alerts)
        return "delivered"
    if alerts == previous:
        return "unchanged"
    if alerts:
        message = f"{label} ALERT: " + ", ".join(alerts)
    else:
        message = f"{label} RECOVERED: previous alerts cleared"
    sender(message)
    write_state(state_file, alerts)
    return "delivered"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-file", required=True, type=Path)
    parser.add_argument("--state-file", required=True, type=Path)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--chat-id", required=True)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval_seconds < 30:
        parser.error("interval must be at least 30 seconds")
    while True:
        report = read_health(args.status_file)
        try:
            outcome = notify_transition(
                report, args.state_file,
                sender=lambda message: send_telegram(
                    args.token_file.read_text(encoding="utf-8").strip(),
                    args.chat_id, message),
            )
        except Exception as error:
            # Never print the URL, token, chat ID or raw exception text.
            print(json.dumps({"status": "delivery_failed", "error_type": type(error).__name__}),
                  flush=True)
            if args.once:
                return 2
        else:
            print(json.dumps({"status": outcome, "alerts": report["alerts"]}), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
