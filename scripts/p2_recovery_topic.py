"""Export or restore the retained P2 Kafka suffix for an isolated checkpoint drill."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import time


TOPIC = "market_price_validated"
SCHEMA = "p2-recovery-topic-v1"


def _encoded(value: bytes | None) -> str | None:
    return base64.b64encode(value).decode("ascii") if value is not None else None


def _decoded(value: str | None) -> bytes | None:
    return base64.b64decode(value, validate=True) if value is not None else None


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_export(directory: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("topic") != TOPIC:
        raise ValueError("Unknown P2 topic export")
    records_file = directory / "records.jsonl"
    if records_file.is_symlink() or digest(records_file) != manifest.get("records_sha256"):
        raise ValueError("P2 topic records checksum differs")
    bounds = {int(key): value for key, value in manifest["partitions"].items()}
    if not bounds or any(not isinstance(value.get("beginning"), int) or
                         value["beginning"] < 0 or
                         not isinstance(value.get("end"), int) or
                         value["end"] < value["beginning"]
                         for value in bounds.values()):
        raise ValueError("P2 topic export bounds are invalid")
    expected = {partition: value["beginning"] for partition, value in bounds.items()}
    records = []
    with records_file.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            partition = record["partition"]
            if partition not in expected or record["offset"] != expected[partition]:
                raise ValueError("P2 topic records have a gap or unexpected partition")
            _decoded(record["key"])
            if _decoded(record["value"]) is None:
                raise ValueError("P2 validated message has no value")
            for name, value in record["headers"]:
                if not isinstance(name, str):
                    raise ValueError("P2 topic header name is invalid")
                _decoded(value)
            expected[partition] += 1
            records.append(record)
    if (expected != {partition: value["end"] for partition, value in bounds.items()}
            or len(records) != manifest.get("record_count")):
        raise ValueError("P2 topic export count differs from offsets")
    return manifest, records


def export_topic(directory: Path, bootstrap: str, retention_ms: int) -> dict:
    from kafka import KafkaConsumer, TopicPartition

    if directory.exists():
        raise FileExistsError(f"Export directory already exists: {directory}")
    consumer = KafkaConsumer(bootstrap_servers=bootstrap, enable_auto_commit=False)
    try:
        partitions = consumer.partitions_for_topic(TOPIC)
        if not partitions:
            raise ValueError("P2 topic has no partitions")
        tps = [TopicPartition(TOPIC, partition) for partition in sorted(partitions)]
        beginning = consumer.beginning_offsets(tps)
        end = consumer.end_offsets(tps)
        directory.mkdir(parents=True, mode=0o700)
        records_file = directory / "records.jsonl"
        count = 0
        with records_file.open("x", encoding="utf-8") as stream:
            for tp in tps:
                consumer.assign([tp])
                consumer.seek(tp, beginning[tp])
                next_offset = beginning[tp]
                deadline = time.monotonic() + 60
                while next_offset < end[tp]:
                    messages = consumer.poll(timeout_ms=1000, max_records=500).get(tp, [])
                    if not messages:
                        if time.monotonic() > deadline:
                            raise TimeoutError("P2 topic export made no progress")
                        continue
                    for message in messages:
                        if message.offset != next_offset or message.offset >= end[tp]:
                            raise ValueError("P2 topic changed or has an offset gap")
                        record = {
                            "partition": tp.partition, "offset": message.offset,
                            "timestamp_ms": message.timestamp,
                            "key": _encoded(message.key), "value": _encoded(message.value),
                            "headers": [[name, _encoded(value)] for name, value in message.headers],
                        }
                        stream.write(json.dumps(record, sort_keys=True) + "\n")
                        next_offset += 1
                        count += 1
                    deadline = time.monotonic() + 60
        records_file.chmod(0o600)
        if consumer.end_offsets(tps) != end or consumer.beginning_offsets(tps) != beginning:
            raise ValueError("P2 topic moved during export")
        manifest = {
            "schema": SCHEMA, "topic": TOPIC, "retention_ms": retention_ms,
            "partitions": {str(tp.partition): {"beginning": beginning[tp], "end": end[tp]} for tp in tps},
            "record_count": count, "records_sha256": digest(records_file),
        }
        with (directory / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2)
            stream.write("\n")
        verify_export(directory)
        return manifest
    finally:
        consumer.close()


def restore_topic(directory: Path, bootstrap: str) -> dict:
    from kafka import KafkaAdminClient, KafkaProducer
    from kafka.admin import NewTopic

    manifest, records = verify_export(directory)
    admin = KafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        if TOPIC in admin.list_topics():
            raise ValueError("Restore target topic already exists")
        admin.create_topics([NewTopic(
            name=TOPIC, num_partitions=len(manifest["partitions"]),
            replication_factor=1,
            topic_configs={"retention.ms": str(manifest["retention_ms"])},
        )])
    finally:
        admin.close()
    producer = KafkaProducer(bootstrap_servers=bootstrap, acks="all", retries=3,
                             max_in_flight_requests_per_connection=1)
    try:
        # Retention may have removed old records. Pad only the disposable target
        # so the retained suffix and the copied Spark checkpoint keep their
        # original offsets. A pre-retention replay is unavailable.
        for partition, bounds in sorted(manifest["partitions"].items(), key=lambda item: int(item[0])):
            for _ in range(bounds["beginning"]):
                result = producer.send(
                    TOPIC, partition=int(partition), key=b"p2-recovery-padding",
                    value=b"", headers=[("p2_recovery_padding", b"true")],
                ).get(timeout=30)
            if bounds["beginning"] and result.offset != bounds["beginning"] - 1:
                raise ValueError("Restored Kafka padding offset differs")
        for record in records:
            result = producer.send(
                TOPIC, key=_decoded(record["key"]), value=_decoded(record["value"]),
                partition=record["partition"],
                headers=[(name, _decoded(value)) for name, value in record["headers"]],
            ).get(timeout=30)
            if result.partition != record["partition"] or result.offset != record["offset"]:
                raise ValueError("Restored Kafka offset differs from source")
        producer.flush(timeout=30)
    finally:
        producer.close()
    verify_target(directory, bootstrap)
    return manifest


def verify_target(directory: Path, bootstrap: str, *, allow_appended: bool = False) -> dict:
    from kafka import KafkaConsumer, TopicPartition

    manifest, records = verify_export(directory)
    by_partition: dict[int, list[dict]] = {
        int(partition): [] for partition in manifest["partitions"]
    }
    for record in records:
        by_partition[record["partition"]].append(record)
    consumer = KafkaConsumer(bootstrap_servers=bootstrap, enable_auto_commit=False)
    try:
        tps = [TopicPartition(TOPIC, int(key)) for key in manifest["partitions"]]
        beginning, end = consumer.beginning_offsets(tps), consumer.end_offsets(tps)
        for tp in tps:
            expected_end = manifest["partitions"][str(tp.partition)]["end"]
            if (beginning[tp] != 0 or end[tp] < expected_end or
                    (not allow_appended and end[tp] != expected_end)):
                raise ValueError("Restored Kafka topic bounds differ from source")
        for tp in tps:
            consumer.assign([tp])
            consumer.seek(tp, manifest["partitions"][str(tp.partition)]["beginning"])
            expected = by_partition[tp.partition]
            index = 0
            deadline = time.monotonic() + 60
            while index < len(expected):
                batch = consumer.poll(timeout_ms=1000, max_records=500).get(tp, [])
                if not batch:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Restored Kafka topic read-back made no progress")
                    continue
                for message in batch:
                    if index >= len(expected):
                        if (allow_appended and message.offset >=
                                manifest["partitions"][str(tp.partition)]["end"]):
                            continue
                        raise ValueError("Restored Kafka topic contains unexpected records")
                    record = expected[index]
                    if (message.offset != record["offset"]
                            or message.key != _decoded(record["key"])
                            or message.value != _decoded(record["value"])
                            or message.headers != [(name, _decoded(value))
                                                   for name, value in record["headers"]]):
                        raise ValueError("Restored Kafka record differs from source")
                    index += 1
                deadline = time.monotonic() + 60
    finally:
        consumer.close()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    exporting = mode.add_parser("export")
    exporting.add_argument("--directory", required=True, type=Path)
    exporting.add_argument("--bootstrap", required=True)
    exporting.add_argument("--retention-ms", type=int, required=True)
    restoring = mode.add_parser("restore")
    restoring.add_argument("--directory", required=True, type=Path)
    restoring.add_argument("--bootstrap", required=True)
    checking = mode.add_parser("verify")
    checking.add_argument("--directory", required=True, type=Path)
    checking.add_argument("--bootstrap", required=True)
    checking.add_argument("--allow-appended", action="store_true")
    args = parser.parse_args()
    if args.mode == "export":
        if args.retention_ms < 0:
            parser.error("retention-ms must be nonnegative")
        result = export_topic(args.directory, args.bootstrap, args.retention_ms)
    elif args.mode == "restore":
        result = restore_topic(args.directory, args.bootstrap)
    else:
        result = verify_target(args.directory, args.bootstrap,
                               allow_appended=args.allow_appended)
    print(json.dumps({"mode": args.mode, "topic": TOPIC,
                      "records": result["record_count"], "partitions": result["partitions"],
                      "records_sha256": result["records_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
