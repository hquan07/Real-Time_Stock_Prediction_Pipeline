"""Monitor same-host backup capacity and retention review without deleting evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import time


SCHEMA = "p5-backup-capacity-v1"
MIN_FREE_BYTES = 10 * 1024**3
MIN_FREE_FRACTION = 0.10
DB_REVIEW_DAYS = 30
P3_REVIEW_DAYS = 180
P2_REVIEW_DAYS = 180


def inspect(directory: Path, *, suffix: str, now: datetime,
            review_days: int) -> dict:
    if not directory.is_dir():
        raise FileNotFoundError(f"Backup directory missing: {directory}")
    usage = shutil.disk_usage(directory)
    items = sorted(path for path in directory.iterdir()
                   if (path.is_file() and path.name.endswith(suffix))
                   or (suffix == "bundle" and path.is_dir() and
                       (path / "manifest.json").is_file()))
    due = [path.name for path in items if
           datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
           < now - timedelta(days=review_days)]
    return {
        "count": len(items), "review_due": due,
        "free_bytes": usage.free,
        "free_fraction": round(usage.free / usage.total, 6),
        "total_bytes": usage.total,
        "latest_name": max(items, key=lambda path: path.stat().st_mtime).name if items else None,
    }


def assess(database: Path, p3: Path, *, now: datetime,
           p2: Path | None = None) -> dict:
    alerts = []
    try:
        db = inspect(database, suffix=".dump", now=now, review_days=DB_REVIEW_DAYS)
        evidence = inspect(p3, suffix="bundle", now=now, review_days=P3_REVIEW_DAYS)
        p2_bundle = (inspect(p2, suffix="bundle", now=now,
                             review_days=P2_REVIEW_DAYS) if p2 else None)
        sources = [("database", db), ("p3", evidence)]
        if p2_bundle is not None:
            sources.append(("p2", p2_bundle))
        for name, value in sources:
            if value["free_bytes"] < MIN_FREE_BYTES or value["free_fraction"] < MIN_FREE_FRACTION:
                alerts.append(f"{name}_backup_disk_low")
            if value["review_due"]:
                alerts.append(f"{name}_backup_retention_review_due")
            if not value["count"]:
                alerts.append(f"{name}_backup_missing")
    except (OSError, ValueError):
        db, evidence, p2_bundle = None, None, None
        alerts.append("backup_capacity_unavailable")
    return {"schema": SCHEMA, "checked_at": now.isoformat(),
            "status": "alert" if alerts else "ok", "alerts": sorted(set(alerts)),
            "database": db, "p3": evidence, "p2": p2_bundle,
            "policy": {"database_review_after_days": DB_REVIEW_DAYS,
                       "p3_review_after_days": P3_REVIEW_DAYS,
                       "p2_review_after_days": P2_REVIEW_DAYS,
                       "minimum_free_bytes": MIN_FREE_BYTES,
                       "minimum_free_fraction": MIN_FREE_FRACTION,
                       "auto_delete": False}}


def write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def check_status(path: Path, *, now: datetime) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.fromisoformat(payload["checked_at"])
        if (payload.get("schema") != SCHEMA or stamp.tzinfo is None or
                not timedelta(0) <= now - stamp <= timedelta(hours=2) or
                not isinstance(payload["alerts"], list)):
            raise ValueError("Backup capacity status stale or invalid")
        return {"status": payload["status"], "alerts": payload["alerts"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "alert", "alerts": ["backup_capacity_monitor_stale"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", type=Path)
    parser.add_argument("--p3-dir", type=Path)
    parser.add_argument("--p2-dir", type=Path)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=3600)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--loop", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        report = check_status(args.status_file, now=datetime.now(timezone.utc))
        print(json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "ok" else 2
    if not args.database_dir or not args.p3_dir or args.interval_seconds < 300:
        parser.error("database-dir, p3-dir and interval of at least 300 seconds are required")
    while True:
        report = assess(args.database_dir, args.p3_dir, now=datetime.now(timezone.utc),
                        p2=args.p2_dir)
        write_status(args.status_file, report)
        print(json.dumps({"status": report["status"], "alerts": report["alerts"]}),
              flush=True)
        if not args.loop:
            return 0 if report["status"] == "ok" else 2
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
