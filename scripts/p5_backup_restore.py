"""Verify a consistent PostgreSQL dump by restoring into a new isolated database."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import uuid4

import psycopg2
from psycopg2 import sql

from stock_pipeline.config.settings import DatabaseSettings


def fingerprints(connection):
    with connection.cursor() as cursor:
        cursor.execute("SET TIME ZONE 'UTC'")
        cursor.execute("SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")
        names = [row[0] for row in cursor.fetchall()]
        result = {}
        for name in names:
            cursor.execute(sql.SQL("SELECT count(*),md5(coalesce(string_agg(md5(row_to_json(t)::text),'' ORDER BY md5(row_to_json(t)::text)),'')) FROM public.{} t").format(sql.Identifier(name)))
            count, digest = cursor.fetchone()
            result[name] = {"rows": count, "rows_md5": digest}
        return result


def write_status(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, sort_keys=True)
    os.replace(temporary, directory/"backup-status.json")


def run_once(directory):
    settings = DatabaseSettings.from_env()
    directory.mkdir(parents=True, exist_ok=True)
    target = "p5_restore_"+uuid4().hex[:16]
    dump = directory/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"-"+target+".dump")
    env = {**os.environ, "PGHOST": settings.host, "PGPORT": str(settings.port),
           "PGUSER": settings.user, "PGPASSWORD": settings.password or ""}
    created = False
    snapshot_at = None
    try:
        with closing(psycopg2.connect(**settings.connect_kwargs())) as source:
            source.set_session(readonly=True, isolation_level="REPEATABLE READ")
            with source.cursor() as cursor:
                cursor.execute("SELECT pg_export_snapshot()")
                snapshot = cursor.fetchone()[0]
                snapshot_at = datetime.now(timezone.utc).isoformat()
            before = fingerprints(source)
            subprocess.run(["pg_dump", "--format=custom", "--no-owner", "--no-acl", "--snapshot", snapshot,
                            "--file", str(dump), settings.database], env=env, check=True, capture_output=True)
        os.chmod(dump, 0o600)
        with closing(psycopg2.connect(**{**settings.connect_kwargs(), "database": "postgres"})) as admin:
            admin.autocommit = True
            with admin.cursor() as cursor:
                cursor.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(target)))
                created = True
            started = time.monotonic()
            subprocess.run(["pg_restore", "--no-owner", "--no-acl", "--exit-on-error", "--dbname", target, str(dump)],
                           env=env, check=True, capture_output=True)
            with closing(psycopg2.connect(**{**settings.connect_kwargs(), "database": target})) as restored:
                after = fingerprints(restored)
            if before != after:
                raise RuntimeError("Restored database table fingerprints differ")
            elapsed = time.monotonic()-started
        report = {"completed_at": datetime.now(timezone.utc).isoformat(), "restore_verified": True,
                  "snapshot_at": snapshot_at,
                  "restore_seconds": round(elapsed, 3), "dump_sha256": sha256(dump.read_bytes()).hexdigest(),
                  "dump_file": dump.name, "source_database": settings.database, "verified_tables": before,
                  "scope": "PostgreSQL public tables at exported snapshot"}
        write_status(directory, report)
        print(json.dumps({"restore_verified": True, "restore_seconds": report["restore_seconds"], "tables": len(before)}))
    except Exception:
        write_status(directory, {"completed_at": datetime.now(timezone.utc).isoformat(), "restore_verified": False})
        raise
    finally:
        if created:
            with closing(psycopg2.connect(**{**settings.connect_kwargs(), "database": "postgres"})) as admin:
                admin.autocommit = True
                with admin.cursor() as cursor:
                    cursor.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--interval-hours", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.interval_hours <= 24:
        parser.error("interval-hours must be between 0 and 24")
    while True:
        try:
            run_once(args.directory)
        except Exception:
            if not args.interval_hours:
                raise
            print("Backup/restore verification failed. Inspect backup-status.json.", flush=True)
            # A dependency may still be starting after a host reboot. Retry
            # promptly instead of leaving the failed receipt for a full cycle.
            time.sleep(min(args.interval_hours * 3600, 300))
            continue
        if not args.interval_hours:
            return
        time.sleep(args.interval_hours * 3600)


if __name__ == "__main__":
    main()
