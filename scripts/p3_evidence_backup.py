"""Export and verify a portable, create-only copy of frozen P3 EOD evidence."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil


SCHEMA = "p3-evidence-bundle-v1"
EVIDENCE_DIRS = ("p3-actions", "p3-daily-manifests")


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def evidence_files(source: Path) -> tuple[list[Path], str]:
    selected: list[Path] = []
    sessions: dict[str, set[str]] = {}
    for folder in EVIDENCE_DIRS:
        directory = source / folder
        files = sorted(directory.glob("*.json"))
        if not files:
            raise ValueError(f"No frozen P3 evidence in {folder}")
        for path in files:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Evidence is not a regular file: {path}")
            session = date.fromisoformat(path.stem).isoformat()
            payload = json.loads(path.read_text(encoding="utf-8"))
            recorded = (payload.get("session") if folder == "p3-actions"
                        else payload.get("report", {}).get("cutoff_session"))
            if recorded != session:
                raise ValueError(f"Evidence session does not match filename: {path}")
            sessions.setdefault(folder, set()).add(session)
            selected.append(path)
    if not sessions["p3-daily-manifests"].issubset(sessions["p3-actions"]):
        raise ValueError("A frozen P3 daily manifest has no action snapshot")
    selected.extend(sorted(source.glob("p3-research-manifest-*.json")))
    for path in selected:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Evidence is not a regular file: {path}")
    return selected, max(sessions["p3-daily-manifests"])


def create_bundle(source: Path, bundle: Path) -> dict:
    source = source.resolve()
    files, latest = evidence_files(source)
    if bundle.exists():
        raise FileExistsError(f"Bundle already exists: {bundle}")
    bundle.mkdir(parents=True, exist_ok=False)
    entries = []
    for path in files:
        relative = path.relative_to(source)
        original_hash = digest(path)
        destination = bundle / "evidence" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        if digest(path) != original_hash or digest(destination) != original_hash:
            raise ValueError(f"Evidence changed during copy: {relative}")
        entries.append({"path": relative.as_posix(), "bytes": destination.stat().st_size,
                        "sha256": original_hash})
    manifest = {
        "schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
        "latest_complete_session": latest, "files": entries,
        "file_count": len(entries),
    }
    with (bundle / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    verify_bundle(bundle)
    return manifest


def verify_bundle(bundle: Path, *, manifest_sha256: str | None = None) -> dict:
    manifest_path = bundle / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("P3 evidence bundle manifest is missing or linked")
    if manifest_sha256 is not None and digest(manifest_path) != manifest_sha256:
        raise ValueError("P3 evidence bundle manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or not isinstance(manifest.get("files"), list):
        raise ValueError("Unknown or malformed P3 evidence bundle")
    entries = manifest["files"]
    if manifest.get("file_count") != len(entries) or not entries:
        raise ValueError("P3 evidence bundle file count differs")
    expected = set()
    for item in entries:
        relative = PurePosixPath(item["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Unsafe evidence path in bundle")
        if not ((len(relative.parts) == 2 and relative.parts[0] in EVIDENCE_DIRS
                 and relative.suffix == ".json")
                or (len(relative.parts) == 1 and relative.name.startswith(
                    "p3-research-manifest-") and relative.suffix == ".json")):
            raise ValueError("Unexpected path in P3 evidence bundle")
        if relative.as_posix() in expected:
            raise ValueError("Duplicate evidence path in bundle")
        expected.add(relative.as_posix())
        path = bundle / "evidence" / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"P3 evidence missing or changed: {relative}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"P3 evidence checksum mismatch: {relative}")
    present = list((bundle / "evidence").rglob("*"))
    if any(p.is_symlink() for p in present):
        raise ValueError("P3 evidence bundle contains a symlink")
    actual = {p.relative_to(bundle / "evidence").as_posix()
              for p in present if p.is_file()}
    if actual != expected:
        raise ValueError("P3 evidence bundle has unlisted or missing files")
    latest = manifest.get("latest_complete_session")
    if not isinstance(latest, str) or not {
        f"p3-actions/{latest}.json", f"p3-daily-manifests/{latest}.json"
    }.issubset(expected):
        raise ValueError("Latest P3 session lacks a complete evidence pair")
    return manifest


def restore_bundle(bundle: Path, destination: Path, *,
                   manifest_sha256: str | None = None) -> dict:
    manifest = verify_bundle(bundle, manifest_sha256=manifest_sha256)
    if destination.exists():
        raise FileExistsError(f"Restore target already exists: {destination}")
    if bundle.resolve() in destination.resolve().parents:
        raise ValueError("Restore target cannot be inside the evidence bundle")
    destination.mkdir(parents=True, exist_ok=False)
    for item in manifest["files"]:
        relative = Path(item["path"])
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / "evidence" / relative, target)
        if digest(target) != item["sha256"]:
            raise ValueError(f"Restored P3 evidence checksum mismatch: {relative}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--source", required=True, type=Path)
    create.add_argument("--bundle", required=True, type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("--bundle", required=True, type=Path)
    verify.add_argument("--manifest-sha256")
    restore = commands.add_parser("restore")
    restore.add_argument("--bundle", required=True, type=Path)
    restore.add_argument("--destination", required=True, type=Path)
    restore.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if args.command == "create":
        result = create_bundle(args.source, args.bundle)
    elif args.command == "restore":
        result = restore_bundle(args.bundle, args.destination,
                                manifest_sha256=args.manifest_sha256)
    else:
        result = verify_bundle(args.bundle, manifest_sha256=args.manifest_sha256)
    print(json.dumps({"command": args.command, "file_count": result["file_count"],
                      "latest_complete_session": result["latest_complete_session"],
                      "manifest_sha256": digest(args.bundle / "manifest.json"),
                      "status": "verified"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
