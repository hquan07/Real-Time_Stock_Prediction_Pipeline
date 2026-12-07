"""Upload a verified P3 bundle to S3/MinIO and download it for a restore drill."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from uuid import uuid4

if __package__:
    from scripts.p3_evidence_backup import create_bundle, digest, restore_bundle, verify_bundle
else:
    from p3_evidence_backup import create_bundle, digest, restore_bundle, verify_bundle


def aws(*args: str, endpoint: str | None = None) -> dict:
    command = ["aws", "--no-cli-pager"]
    if endpoint:
        if not endpoint.startswith("https://"):
            raise ValueError("Off-host S3/MinIO endpoint must use HTTPS")
        command += ["--endpoint-url", endpoint]
    command += ["s3api", *args, "--output", "json"]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True,
                                env={**os.environ, "AWS_EC2_METADATA_DISABLED": "true"})
    except FileNotFoundError:
        raise RuntimeError("AWS CLI v2 is required for off-host backup") from None
    except subprocess.CalledProcessError:
        # AWS CLI stderr may contain endpoint or credential diagnostics.
        raise RuntimeError("S3 operation failed; inspect AWS CLI configuration locally") from None
    return json.loads(result.stdout or "{}")


def pack_bundle(bundle: Path, archive: Path) -> None:
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(bundle.rglob("*")):
            if path.is_symlink():
                raise ValueError("Bundle contains a symlink")
            if path.is_file():
                stream.add(path, arcname=path.relative_to(bundle).as_posix(), recursive=False)


def unpack_bundle(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream.getmembers():
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or not path.parts):
                raise ValueError("Unsafe archive entry")
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as source, target.open("xb") as output:
                if source is None:
                    raise ValueError("Archive entry is unreadable")
                while block := source.read(1024 * 1024):
                    output.write(block)


def upload_and_drill(source: Path, *, bucket: str, prefix: str,
                     endpoint: str | None = None) -> dict:
    if not bucket or not prefix.strip("/") or ".." in prefix.split("/"):
        raise ValueError("Provide a bucket and safe nonempty key prefix")
    with tempfile.TemporaryDirectory(prefix="p3-offhost-") as scratch:
        root = Path(scratch)
        bundle = root / "bundle"
        manifest = create_bundle(source, bundle)
        manifest_hash = digest(bundle / "manifest.json")
        archive = root / "p3-evidence.tar.gz"
        pack_bundle(bundle, archive)
        archive_hash = digest(archive)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        key = f"{prefix.strip('/')}/{stamp}-{uuid4().hex}/p3-evidence.tar.gz"
        aws("put-object", "--bucket", bucket, "--key", key,
            "--body", str(archive), "--metadata",
            f"sha256={archive_hash},manifest-sha256={manifest_hash}",
            "--if-none-match", "*", endpoint=endpoint)
        head = aws("head-object", "--bucket", bucket, "--key", key,
                   endpoint=endpoint)
        metadata = head.get("Metadata", {})
        if (head.get("ContentLength") != archive.stat().st_size
                or metadata.get("sha256") != archive_hash
                or metadata.get("manifest-sha256") != manifest_hash):
            raise ValueError("Off-host object metadata differs from upload")
        downloaded = root / "downloaded.tar.gz"
        aws("get-object", "--bucket", bucket, "--key", key, str(downloaded),
            endpoint=endpoint)
        if digest(downloaded) != archive_hash:
            raise ValueError("Off-host download checksum mismatch")
        unpack_bundle(downloaded, root / "retrieved")
        verify_bundle(root / "retrieved", manifest_sha256=manifest_hash)
        restored = root / "restored-evidence"
        restore_bundle(root / "retrieved", restored, manifest_sha256=manifest_hash)
        if not restored.is_dir():
            raise ValueError("Off-host restore drill did not complete")
        return {"status": "off_host_restore_verified", "bucket": bucket, "key": key,
                "archive_sha256": archive_hash, "manifest_sha256": manifest_hash,
                "latest_complete_session": manifest["latest_complete_session"],
                "file_count": manifest["file_count"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--endpoint", help="HTTPS endpoint for remote MinIO; omit for AWS S3")
    parser.add_argument("--report", required=True, type=Path,
                        help="New local receipt path; never overwrite an earlier receipt")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists")
    result = upload_and_drill(args.source, bucket=args.bucket,
                              prefix=args.prefix, endpoint=args.endpoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
