"""Create a verified, same-host Kafka/checkpoint/PostgreSQL recovery bundle."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

import psycopg2

from scripts.p2_recovery_topic import TOPIC, digest, export_topic, verify_export
from scripts.p5_backup_restore import run_once as verified_database_dump
from stock_pipeline.config.settings import DatabaseSettings


SCHEMA = "p2-coordinated-backup-v1"
STATUS_NAME = "p2-backup-status.json"
JOB_PREFIX = "market-price-v1-"


def committed_checkpoint(path: Path) -> tuple[int | None, dict[int, int], int | None, int | None]:
    commits = path / "commits"
    batches = [int(item.name) for item in commits.iterdir() if item.name.isdecimal()] if commits.exists() else []
    if not batches:
        return None, {}, None, None
    batch_id = max(batches)
    lines = (path / "offsets" / str(batch_id)).read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or lines[0] != "v1":
        raise ValueError("P2 committed offset log is invalid")
    metadata = json.loads(lines[1])
    offsets = json.loads(lines[2]).get(TOPIC, {})
    return batch_id, {int(key): int(value) for key, value in offsets.items()}, None, int(metadata["batchTimestampMs"])


def checkpoint_inventory(root: Path) -> list[dict]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("P2 checkpoint directory is missing or linked")
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("P2 checkpoint contains a symbolic link")
        if path.is_file():
            entries.append({"path": path.relative_to(root).as_posix(),
                            "sha256": digest(path), "bytes": path.stat().st_size})
    if not entries:
        raise ValueError("P2 checkpoint is empty")
    return entries


def topic_bounds(bootstrap: str) -> dict[int, dict[str, int]]:
    from kafka import KafkaConsumer, TopicPartition

    with closing(KafkaConsumer(bootstrap_servers=bootstrap,
                               enable_auto_commit=False)) as consumer:
        partitions = consumer.partitions_for_topic(TOPIC)
        if not partitions:
            raise ValueError("P2 validated topic is unavailable")
        tps = [TopicPartition(TOPIC, number) for number in sorted(partitions)]
        beginning, end = consumer.beginning_offsets(tps), consumer.end_offsets(tps)
        return {tp.partition: {"beginning": beginning[tp], "end": end[tp]}
                for tp in tps}


def database_state(job_id: str) -> dict:
    with closing(psycopg2.connect(**DatabaseSettings.from_env().connect_kwargs())) as db:
        db.set_session(readonly=True, isolation_level="REPEATABLE READ")
        with db.cursor() as cursor:
            cursor.execute("""SELECT max(batch_id), count(*) FROM public.market_price_stream_batches
                              WHERE job_id = %s""", (job_id,))
            last_batch, batches = cursor.fetchone()
            cursor.execute("""SELECT count(*) FROM public.market_price_stream_stage
                              WHERE job_id = %s""", (job_id,))
            staged = cursor.fetchone()[0]
            cursor.execute("""SELECT count(*) FROM public.market_price_outbox
                              WHERE topic = 'market_price_dlq' AND sent_at IS NULL""")
            pending_dlq = cursor.fetchone()[0]
            return {"last_batch": last_batch, "batches": batches,
                    "staged": staged, "pending_dlq": pending_dlq}


def source_state(checkpoint: Path, bootstrap: str, job_id: str) -> dict:
    before = checkpoint_inventory(checkpoint)
    batch_id, committed, _, _ = committed_checkpoint(checkpoint)
    bounds = topic_bounds(bootstrap)
    db = database_state(job_id)
    after = checkpoint_inventory(checkpoint)
    if before != after:
        raise ValueError("P2 checkpoint changed while inspecting source")
    if (batch_id is None or set(committed) != set(bounds)
            or any(value["beginning"] > committed[part] or
                   committed[part] != value["end"]
                   for part, value in bounds.items())
            or db["last_batch"] != batch_id or db["batches"] != batch_id + 1
            or db["staged"] or db["pending_dlq"]):
        raise ValueError("P2 source is not at a consistent quiet point")
    return {"batch_id": batch_id,
            "offsets": {str(part): value["end"] for part, value in bounds.items()},
            "topic_beginning": {str(part): value["beginning"] for part, value in bounds.items()},
            "database": db, "checkpoint_files": before}


def registry_schema(url: str, contract: Path) -> dict:
    with urlopen(url.rstrip("/") + "/subjects/market_price_validated-value/versions/1",
                 timeout=10) as response:
        metadata = json.load(response)
    checked_in = json.loads(contract.read_text(encoding="utf-8"))
    if (metadata.get("schemaType", "AVRO") != "AVRO"
            or json.loads(metadata["schema"]) != checked_in or int(metadata["id"]) != 1):
        raise ValueError("P2 Schema Registry differs from checked-in Avro v1")
    return {"subject": "market_price_validated-value", "version": 1,
            "id": int(metadata["id"]), "schema_sha256": digest(contract)}


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_status(destination: Path, payload: dict) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=destination, prefix=".p2-status-",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, destination / STATUS_NAME)
    finally:
        temporary.unlink(missing_ok=True)


def verify_bundle(bundle: Path) -> dict:
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError("P2 backup bundle is missing or linked")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("P2 backup manifest schema differs")
    files = manifest["files"]
    if (any(path.is_symlink() for path in bundle.rglob("*"))
            or {path.relative_to(bundle).as_posix() for path in bundle.rglob("*")
                if path.is_file()} != set(files) | {"manifest.json"}):
        raise ValueError("P2 backup file inventory differs")
    for name, expected in files.items():
        if (not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts
                or (bundle / name).is_symlink() or digest(bundle / name) != expected):
            raise ValueError("P2 backup file checksum differs")
    topic, _ = verify_export(bundle / "topic")
    if topic["records_sha256"] != manifest["topic_records_sha256"]:
        raise ValueError("P2 backup topic manifest differs")
    if checkpoint_inventory(bundle / "checkpoint") != manifest["checkpoint_files"]:
        raise ValueError("P2 backup checkpoint differs")
    receipt = json.loads((bundle / "database" / "backup-status.json").read_text())
    if (receipt.get("restore_verified") is not True or
            receipt.get("dump_sha256") != files["database/" + receipt["dump_file"]]):
        raise ValueError("P2 backup database restore receipt differs")
    return manifest


def run_cycle(destination: Path, checkpoint: Path, bootstrap: str,
              registry_url: str, contract: Path, environment: str,
              retention_ms: int) -> dict:
    if not environment.isidentifier() or not environment.islower():
        raise ValueError("PIPELINE_ENV is invalid")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".cycle.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        job_id = JOB_PREFIX + environment
        initial = source_state(checkpoint, bootstrap, job_id)
        schema = registry_schema(registry_url, contract)
        with tempfile.TemporaryDirectory(dir=destination, prefix=".p2-staging-") as scratch:
            bundle = Path(scratch) / "bundle"
            bundle.mkdir(mode=0o700)
            db_dir = bundle / "database"
            verified_database_dump(db_dir)
            receipt = json.loads((db_dir / "backup-status.json").read_text())
            if receipt.get("restore_verified") is not True:
                raise ValueError("P2 database dump was not restore verified")
            shutil.copytree(checkpoint, bundle / "checkpoint", symlinks=True)
            if checkpoint_inventory(bundle / "checkpoint") != initial["checkpoint_files"]:
                raise ValueError("P2 checkpoint copy differs from source")
            exported = export_topic(bundle / "topic", bootstrap, retention_ms)
            if {key: value["end"] for key, value in exported["partitions"].items()} != initial["offsets"]:
                raise ValueError("P2 topic export differs from checkpoint offsets")
            if {key: value["beginning"] for key, value in exported["partitions"].items()} != initial["topic_beginning"]:
                raise ValueError("P2 topic retention boundary moved during backup")
            if source_state(checkpoint, bootstrap, job_id) != initial:
                raise ValueError("P2 source changed during coordinated backup")
            files = {path.relative_to(bundle).as_posix(): digest(path)
                     for path in sorted(bundle.rglob("*")) if path.is_file()}
            manifest = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
                        "job_id": job_id, "source": initial, "registry": schema,
                        "files": files, "checkpoint_files": initial["checkpoint_files"],
                        "topic_records_sha256": exported["records_sha256"],
                        "scope": "quiet-point same-host P2 recovery; no host-loss protection"}
            write_json(bundle / "manifest.json", manifest)
            verify_bundle(bundle)
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + digest(bundle / "manifest.json")[:16]
            published = destination / name
            os.rename(bundle, published)
        status = {"schema": SCHEMA, "status": "verified", "checked_at": datetime.now(timezone.utc).isoformat(),
                  "bundle_name": name, "manifest_sha256": digest(published / "manifest.json"),
                  "batch_id": initial["batch_id"], "offsets": initial["offsets"]}
        write_status(destination, status)
        return status


def assess_health(destination: Path, *, now: datetime,
                  max_age: timedelta = timedelta(hours=14)) -> dict:
    try:
        status = json.loads((destination / STATUS_NAME).read_text(encoding="utf-8"))
        checked = datetime.fromisoformat(status["checked_at"])
        name = status["bundle_name"]
        if (not isinstance(name, str) or status.get("schema") != SCHEMA
                or status.get("status") != "verified"
                or checked.tzinfo is None or not timedelta(0) <= now - checked <= max_age
                or Path(name).name != name or not name):
            raise ValueError("P2 backup status invalid or stale")
        bundle = destination / name
        if digest(bundle / "manifest.json") != status["manifest_sha256"]:
            raise ValueError("P2 backup manifest checksum differs")
        verify_bundle(bundle)
        return {"status": "ok", "batch_id": status["batch_id"]}
    except Exception:
        # Corrupt manifests and receipts must become an alert, not an
        # apparently healthy but crashed healthcheck.
        return {"status": "alert", "code": "p2_backup_unverified"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bootstrap")
    parser.add_argument("--registry-url")
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--environment")
    parser.add_argument("--retention-ms", type=int, default=15552000000)
    parser.add_argument("--interval-seconds", type=int, default=43200)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--loop", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        result = assess_health(args.destination, now=datetime.now(timezone.utc))
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "ok" else 2
    if (not all((args.checkpoint, args.bootstrap, args.registry_url,
                 args.contract, args.environment)) or args.interval_seconds < 300
            or args.retention_ms <= 0):
        parser.error("source paths, network endpoints and valid intervals are required")
    while True:
        try:
            result = run_cycle(args.destination, args.checkpoint, args.bootstrap,
                               args.registry_url, args.contract, args.environment,
                               args.retention_ms)
            print(json.dumps({"status": result["status"], "batch_id": result["batch_id"]}), flush=True)
            delay = args.interval_seconds
        except Exception as error:
            write_status(args.destination, {"schema": SCHEMA, "status": "failed",
                                            "checked_at": datetime.now(timezone.utc).isoformat(),
                                            "error_type": type(error).__name__})
            print(json.dumps({"status": "failed", "error_type": type(error).__name__}), flush=True)
            delay = min(args.interval_seconds, 300)
            if not args.loop:
                return 2
        if not args.loop:
            return 0
        time.sleep(delay)


if __name__ == "__main__":
    raise SystemExit(main())
