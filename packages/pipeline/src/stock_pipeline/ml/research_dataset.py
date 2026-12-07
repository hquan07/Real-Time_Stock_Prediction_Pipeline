"""Verified, retrospective price-only dataset for P3 model experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stock_pipeline.ml.feature_engineering.features import build_features


FEATURE_COLUMNS = (
    "log_return", "ma_5", "ma_10", "volatility_10",
    "close_lag_1", "close_lag_5", "close_lag_10",
)
FEATURE_CONTRACT_VERSION = "p3-price-only-features-v1"
MANIFEST_POLICY = "p3-price-only-retrospective-v1"
FUTURE_MANIFEST_POLICY = "p3-price-only-future-development-v1"
FEATURE_CONTRACT_PATH = Path(__file__).with_name("research_feature_contract.json")


def load_feature_contract() -> dict:
    contract = json.loads(FEATURE_CONTRACT_PATH.read_text(encoding="utf-8"))
    if contract.get("version") != FEATURE_CONTRACT_VERSION or tuple(
        item["name"] for item in contract["features"]
    ) != FEATURE_COLUMNS:
        raise ValueError("Research feature contract does not match implementation")
    return contract


def load_manifest(path: Path) -> tuple[dict, pd.DataFrame]:
    """Reject changed, incomplete or mixed-source snapshots before training."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    report, rows = payload["report"], payload["rows"]
    if payload.get("policy") not in {MANIFEST_POLICY, FUTURE_MANIFEST_POLICY}:
        raise ValueError("Unknown research manifest policy")
    if payload["policy"] == FUTURE_MANIFEST_POLICY:
        protocol = json.loads(Path(__file__).with_name(
            "p3_future_development_protocol.json").read_text(encoding="utf-8"))
        if (report.get("verified_development_protocol") != protocol["version"]
                or report.get("first_session") != protocol["first_session"]
                or report.get("cutoff_session") != protocol["last_development_session"]
                or report.get("holdout_first_session") != protocol["holdout_first_session"]
                or report.get("holdout_sessions_planned") != protocol["planned_holdout_sessions"]
                or report.get("holdout_sessions") != 0
                or report.get("lookback_sessions") != 42):
            raise ValueError("Future development manifest differs from fixed protocol")
    if not report.get("data_ready") or report.get("promotion_ready"):
        raise ValueError("Manifest is not a frozen research-only dataset")
    if report.get("source") != "yfinance" or report.get("interval") != "1d":
        raise ValueError("Manifest is not YFinance daily Gold")
    if len(rows) != report.get("rows"):
        raise ValueError("Manifest row count changed")
    canonical = json.dumps(
        sorted(rows, key=lambda row: (row["session"], row["symbol"], row["event_id"])),
        sort_keys=True, separators=(",", ":"), default=str,
    )
    if sha256(canonical.encode("utf-8")).hexdigest() != report.get("fingerprint_sha256"):
        raise ValueError("Manifest fingerprint mismatch")
    frame = pd.DataFrame(rows)
    required = {
        "symbol", "session", "event_id", "as_of_time", "quality_finished_at",
        "quality_run_id", "open", "high", "low", "close", "volume",
    }
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("Manifest is missing required Gold columns")
    if set(frame["symbol"]) != set(report["symbols"]):
        raise ValueError("Manifest universe differs from report")
    if frame.duplicated(["symbol", "session"]).any():
        raise ValueError("Manifest contains duplicate symbol sessions")
    frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
    frame["quality_finished_at"] = pd.to_datetime(frame["quality_finished_at"], utc=True)
    snapshot = datetime.fromisoformat(report["snapshot_at"]).astimezone(timezone.utc)
    if (frame["as_of_time"] > snapshot).any() or (
        frame["as_of_time"] < frame["quality_finished_at"]
    ).any():
        raise ValueError("Manifest violates Gold availability cutoff")
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[["open", "high", "low", "close", "volume"]].to_numpy()).all():
        raise ValueError("Manifest contains nonfinite OHLCV")
    frame = frame.rename(columns={"symbol": "ticker", "session": "date"})
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return report, frame.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_research_features(frame: pd.DataFrame, *, holdout_first_session: str) -> pd.DataFrame:
    """Create same-symbol targets without reading holdout labels or features."""
    load_feature_contract()
    holdout = pd.Timestamp(holdout_first_session, tz="UTC")
    ordered = frame.loc[frame["date"] < holdout].sort_values(["ticker", "date"]).copy()
    if ordered.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date before feature generation")
    ordered["target_session"] = ordered.groupby("ticker", sort=False)["date"].shift(-1)
    featured = build_features(ordered, is_training=True)
    featured["target_session"] = pd.to_datetime(featured["target_session"], utc=True)
    if featured["target_session"].isna().any():
        raise ValueError("A training row has no next-session label")
    if not np.isfinite(featured[list(FEATURE_COLUMNS) + ["target_return"]].to_numpy()).all():
        raise ValueError("Nonfinite research feature or target")
    if (featured["target_session"] >= holdout).any():
        raise ValueError("Development target reaches the sealed holdout")
    return featured.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_as_of_features(frame: pd.DataFrame, *, as_of_session: str) -> pd.DataFrame:
    """Compute inference features using only prices known through as_of_session."""
    load_feature_contract()
    cutoff = pd.Timestamp(as_of_session, tz="UTC")
    available = frame.loc[frame["date"] <= cutoff]
    if available.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date before as-of feature generation")
    featured = build_features(available, is_training=False)
    latest = featured.loc[featured["date"] == cutoff]
    if latest.empty or set(latest["ticker"]) != set(available["ticker"]):
        raise ValueError("Some symbols lack as-of features")
    if not np.isfinite(latest[list(FEATURE_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite as-of feature")
    return latest[["ticker", "date", *FEATURE_COLUMNS]].sort_values("ticker").reset_index(drop=True)
