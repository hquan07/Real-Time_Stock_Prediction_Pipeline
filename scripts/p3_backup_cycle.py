"""Run one idempotent P3 off-host backup cycle after a new complete EOD session."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

if __package__:
    from scripts.p3_evidence_backup import evidence_files
    from scripts.p3_s3_backup import upload_and_drill
else:
    from p3_evidence_backup import evidence_files
    from p3_s3_backup import upload_and_drill


def run_cycle(source: Path, receipt_dir: Path, *, bucket: str, prefix: str,
              endpoint: str | None = None) -> dict:
    receipt_dir.mkdir(parents=True, exist_ok=True)
    with (receipt_dir / ".cycle.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, latest = evidence_files(source)
        receipt_path = receipt_dir / f"{latest}.json"
        if receipt_path.exists():
            prior = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (prior.get("status") != "off_host_restore_verified"
                    or prior.get("latest_complete_session") != latest):
                raise ValueError("Existing off-host receipt is invalid")
            return {"status": "already_verified", "latest_complete_session": latest,
                    "receipt": str(receipt_path)}
        result = upload_and_drill(source, bucket=bucket, prefix=prefix, endpoint=endpoint)
        with receipt_path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
        return {"status": result["status"], "latest_complete_session": latest,
                "receipt": str(receipt_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--receipt-dir", required=True, type=Path)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--endpoint", help="HTTPS endpoint for S3-compatible storage; omit for AWS S3")
    args = parser.parse_args()
    result = run_cycle(args.source, args.receipt_dir, bucket=args.bucket,
                       prefix=args.prefix, endpoint=args.endpoint)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
