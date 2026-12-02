"""Create-only local archive for P4 research backtest reports."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

from stock_pipeline.p4.contracts import CONTRACT_VERSION


_RUN_ID = re.compile(r"p4-research-[0-9a-f]{24}")


def _canonical(report: dict) -> bytes:
    if report.get("schema") != CONTRACT_VERSION or (
        report.get("research_only") is not True
    ) or report.get("performance_claim_eligible") is not False or (
        report.get("cost_assumptions_approved") is not False
    ) or not _RUN_ID.fullmatch(str(report.get("run_id", ""))):
        raise ValueError("Only versioned research-only P4 reports can be archived")
    if not isinstance(report.get("events"), list) or not report.get("ticker"):
        raise ValueError("P4 report is missing its event ledger or ticker")
    return (json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ) + "\n").encode("utf-8")


def archive_research_report(*, directory: Path, report: dict) -> dict:
    """Atomically write once; exact replay is idempotent, collision is an error."""
    content = _canonical(report)
    destination = Path(directory) / f"{report['run_id']}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, prefix=".p4-research-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
            status = "created"
        except FileExistsError:
            if destination.read_bytes() != content:
                raise ValueError("Research run ID already exists with different content")
            status = "replayed"
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {
        "status": status, "run_id": report["run_id"],
        "sha256": sha256(content).hexdigest(), "path": str(destination),
        "research_only": True,
    }
