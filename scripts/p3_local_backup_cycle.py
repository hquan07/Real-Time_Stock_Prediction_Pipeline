"""Keep a create-only, verified P3 evidence copy in another local directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

if __package__:
    from scripts.p3_evidence_backup import (
        create_bundle, digest, evidence_files, restore_bundle, verify_bundle,
    )
else:
    from p3_evidence_backup import (
        create_bundle, digest, evidence_files, restore_bundle, verify_bundle,
    )


STATUS_SCHEMA = "p3-local-backup-status-v1"
RECEIPT_SCHEMA = "p3-local-backup-receipt-v1"


def source_inventory(source: Path) -> tuple[list[dict], str, str]:
    files, latest = evidence_files(source)
    entries = [{"path": path.relative_to(source).as_posix(), "sha256": digest(path)}
               for path in files]
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return entries, latest, sha256(encoded.encode("utf-8")).hexdigest()


def write_once(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_status(destination: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=destination, prefix=".p3-backup-status-",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, destination / "p3-local-backup-status.json")
    finally:
        temporary.unlink(missing_ok=True)


def verify_copy(bundle: Path, entries: list[dict], inventory_hash: str) -> dict:
    manifest = verify_bundle(bundle)
    actual = [{"path": item["path"], "sha256": item["sha256"]}
              for item in manifest["files"]]
    if actual != entries:
        raise ValueError("Local backup differs from current source inventory")
    with tempfile.TemporaryDirectory(prefix="p3-local-restore-") as scratch:
        restore_bundle(bundle, Path(scratch) / "restored",
                       manifest_sha256=digest(bundle / "manifest.json"))
    receipt = bundle / "receipt.json"
    if receipt.exists():
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if (record.get("schema") != RECEIPT_SCHEMA
                or record.get("inventory_sha256") != inventory_hash
                or record.get("manifest_sha256") != digest(bundle / "manifest.json")
                or record.get("status") != "same_host_restore_verified"):
            raise ValueError("Local backup receipt is invalid")
    else:
        record = {
            "schema": RECEIPT_SCHEMA, "status": "same_host_restore_verified",
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "inventory_sha256": inventory_hash,
            "manifest_sha256": digest(bundle / "manifest.json"),
            "latest_complete_session": manifest["latest_complete_session"],
            "file_count": manifest["file_count"],
        }
        write_once(receipt, record)
    return record


def run_cycle(source: Path, destination: Path) -> dict:
    source, destination = source.resolve(), destination.resolve()
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Local backup directory must be separate from evidence source")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".cycle.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries, latest, inventory_hash = source_inventory(source)
        bundle = destination / f"{latest}-{inventory_hash[:16]}"
        if not bundle.exists():
            with tempfile.TemporaryDirectory(dir=destination, prefix=".p3-staging-") as staging:
                staged = Path(staging) / "bundle"
                create_bundle(source, staged)
                verify_copy(staged, entries, inventory_hash)
                os.rename(staged, bundle)
        record = verify_copy(bundle, entries, inventory_hash)
        status = {
            "schema": STATUS_SCHEMA, "status": "same_host_restore_verified",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "latest_complete_session": latest, "inventory_sha256": inventory_hash,
            "bundle": str(bundle), "bundle_name": bundle.name,
            "manifest_sha256": record["manifest_sha256"],
            "file_count": record["file_count"],
        }
        write_status(destination, status)
        return status


def assess_health(source: Path, destination: Path, *, now: datetime,
                  max_age: timedelta = timedelta(hours=2)) -> dict:
    try:
        status = json.loads((destination / "p3-local-backup-status.json").read_text(encoding="utf-8"))
        entries, latest, inventory_hash = source_inventory(source)
        observed = datetime.fromisoformat(status["checked_at"])
        bundle_name = status["bundle_name"]
        if (not isinstance(bundle_name, str) or not bundle_name
                or Path(bundle_name).name != bundle_name):
            raise ValueError("Local backup bundle name is invalid")
        bundle = destination / bundle_name
        if (status.get("schema") != STATUS_SCHEMA
                or status.get("status") != "same_host_restore_verified"
                or observed.tzinfo is None
                or not timedelta(0) <= now - observed <= max_age
                or status.get("latest_complete_session") != latest
                or status.get("inventory_sha256") != inventory_hash
                or bundle.is_symlink()
                or not bundle.is_dir()):
            raise ValueError("Local backup status is stale or differs from evidence")
        manifest = verify_bundle(bundle, manifest_sha256=status["manifest_sha256"])
        if ([{"path": item["path"], "sha256": item["sha256"]}
             for item in manifest["files"]] != entries):
            raise ValueError("Local backup bundle differs from source")
        receipt = json.loads((bundle / "receipt.json").read_text(encoding="utf-8"))
        if (receipt.get("schema") != RECEIPT_SCHEMA
                or receipt.get("status") != "same_host_restore_verified"
                or receipt.get("inventory_sha256") != inventory_hash
                or receipt.get("manifest_sha256") != status["manifest_sha256"]):
            raise ValueError("Local backup receipt is invalid")
        return {"status": "ok", "latest_complete_session": latest,
                "bundle": str(bundle)}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "alert", "code": "p3_local_backup_unverified",
                "error_type": type(error).__name__}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--loop", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.interval_seconds < 300:
        parser.error("interval must be at least five minutes")
    if args.check:
        report = assess_health(args.source, args.destination,
                               now=datetime.now(timezone.utc))
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0 if report["status"] == "ok" else 2
    while True:
        try:
            report = run_cycle(args.source, args.destination)
        except Exception as error:
            args.destination.mkdir(parents=True, exist_ok=True)
            write_status(args.destination, {
                "schema": STATUS_SCHEMA, "status": "failed",
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "error_type": type(error).__name__,
            })
            print(json.dumps({"status": "failed", "error_type": type(error).__name__}),
                  flush=True)
            if not args.loop:
                return 2
        else:
            print(json.dumps(report, sort_keys=True), flush=True)
        if not args.loop:
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
