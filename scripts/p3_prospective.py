"""Freeze a confirmation window, capture forecasts, and score later Gold labels."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from p3_research_evaluate import write_report
from stock_pipeline.ml.corporate_actions import audit_action_snapshots, load_owner_policy
from stock_pipeline.ml.point_in_time import audit_next_open_availability
from stock_pipeline.ml.research_dataset import FEATURE_COLUMNS, build_as_of_features, load_manifest
from stock_pipeline.ml.research_evaluation import BASELINE_NAMES, _metrics
from stock_pipeline.ml.research_registry import ResearchRegistry


def _time(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Evidence timestamps must include an offset")
    return result


def _read(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _binding(metadata: dict) -> dict:
    return {key: metadata[key] for key in (
        "version", "code_sha", "dataset_fingerprint_sha256", "symbols", "files",
        "supporting_files_sha256",
    )}


def _window(frozen_at: datetime, count: int) -> list[dict]:
    calendar = xcals.get_calendar("XNYS")
    local_day = pd.Timestamp(frozen_at).tz_convert("America/New_York").date()
    target = calendar.date_to_session(local_day, direction="next")
    if calendar.session_open(target) <= frozen_at:
        target = calendar.next_session(target)
    dates = []
    for _ in range(count):
        dates.append({
            "feature_session": calendar.previous_session(target).date().isoformat(),
            "target_session": target.date().isoformat(),
            "target_open": calendar.session_open(target).isoformat(),
        })
        target = calendar.next_session(target)
    return dates


def freeze_window(path: Path, metadata: dict, policy: dict, now: datetime) -> None:
    if now <= _time(metadata["created_at"]):
        raise ValueError("Confirmation must follow the candidate freeze")
    write_report(path, {
        "schema": "p3-prospective-window-v1", "candidate": _binding(metadata),
        "policy_decision_id": policy["decision_id"], "frozen_at": now.isoformat(),
        "thresholds_decision_id": policy["thresholds_approval"]["decision_id"],
        "window": _window(now, policy["prospective"]["minimum_new_labeled_target_sessions"]),
    })


def _complete(frame: pd.DataFrame, dates: list[date], symbols: list[str]) -> bool:
    dates = set(dates)
    expected = {(day, symbol) for day in dates for symbol in symbols}
    return {(row.date.date(), row.ticker) for row in frame.itertuples()
            if row.date.date() in dates} == expected


def capture(args, registry, metadata, protocol, digest) -> None:
    slot = next((row for row in protocol["window"]
                 if row["feature_session"] == args.session), None)
    if slot is None:
        raise ValueError("Session is outside the registered confirmation window")
    cutoff = _time(slot["target_open"])
    now = datetime.now(timezone.utc)
    if now >= cutoff or now < _time(protocol["frozen_at"]):
        raise ValueError("Forecast must be captured before the target opens")
    report, frame = load_manifest(args.manifest)
    snapshot_at = _time(report["snapshot_at"])
    if report["cutoff_session"] != args.session or snapshot_at > now or (
        snapshot_at >= cutoff or set(report["symbols"]) != set(metadata["symbols"])
    ):
        raise ValueError("Forecast requires a timely manifest for the exact feature session and universe")
    date_key = pd.Timestamp(args.session)
    calendar = xcals.get_calendar("XNYS")
    # Exchange calendar windows include the feature session itself.
    history_days = calendar.sessions_window(date_key, -11).date.tolist()
    if not _complete(frame, history_days, metadata["symbols"]):
        raise ValueError("Forecast lookback has missing Gold sessions")
    features = build_as_of_features(frame, as_of_session=args.session)
    gold = frame.loc[frame["date"] == date_key.tz_localize("UTC")].set_index("ticker")
    rows = []
    for symbol, group in features.groupby("ticker"):
        model = registry.load_model(metadata["version"], symbol, metadata)
        predicted = float(model.predict(group[list(FEATURE_COLUMNS)])[0])
        row = gold.loc[symbol]
        rows.append({
            "ticker": symbol, "event_id": row["event_id"], "quality_run_id": row["quality_run_id"],
            "forecast": predicted,
            "baselines": {"zero_return": 0.0, "previous_close": 0.0,
                          "moving_average_5": float(np.log(group["ma_5"].iloc[0] / row["close"]))},
        })
    captured_at = datetime.now(timezone.utc)
    if captured_at >= cutoff:
        raise ValueError("Forecast generation crossed the target open")
    write_report(args.directory / f"forecast-{args.session}.json", {
        **slot, "protocol_sha256": digest, "captured_at": captured_at.isoformat(),
        "feature_manifest_sha256": report["fingerprint_sha256"], "rows": rows,
    })


def score(args, metadata: dict, protocol: dict, digest: str) -> dict:
    manifest, frame = load_manifest(args.manifest)
    symbols = metadata["symbols"]
    window = protocol["window"]
    calendar = xcals.get_calendar("XNYS")
    first = calendar.sessions_window(window[0]["feature_session"], -11)[0]
    last = pd.Timestamp(window[-1]["target_session"])
    dates = calendar.sessions_in_range(first, last)
    now = datetime.now(timezone.utc)
    if _time(manifest["snapshot_at"]) > now or not _complete(
        frame, dates.date.tolist(), symbols,
    ):
        raise ValueError("Scoring awaits complete Gold through the final target session")
    final_action = args.actions_dir / f"{last.date().isoformat()}.json"
    if not final_action.is_file() and now < calendar.session_open(calendar.next_session(last)):
        raise ValueError("Scoring awaits the final target corporate-action observation")
    frame = frame.loc[frame["date"].isin(dates.tz_localize("UTC"))]
    actions = audit_action_snapshots(
        frame, directory=args.actions_dir, symbols=symbols, snapshot_at=manifest["snapshot_at"],
    )["per_symbol"]
    timely = audit_next_open_availability(frame, symbols=symbols)["per_symbol"]
    gold = frame.set_index(["ticker", "date"])
    actual = []
    forecasts = {name: [] for name in ("candidate", *BASELINE_NAMES)}
    scored_dates = []
    missing_predictions = []
    exclusions = []
    forecast_digests = {}
    for slot in window:
        session = slot["feature_session"]
        target = slot["target_session"]
        path = args.directory / f"forecast-{session}.json"
        if not path.is_file():
            missing_predictions.extend({"session": session, "ticker": symbol} for symbol in symbols)
            continue
        payload, forecast_digests[session] = _read(path)
        if payload.get("protocol_sha256") != digest or any(
            payload.get(key) != value for key, value in slot.items()
        ) or not (_time(protocol["frozen_at"]) <= _time(payload["captured_at"]) < _time(slot["target_open"])):
            raise ValueError(f"Forecast lineage or timing failed for {session}")
        rows = payload["rows"]
        if len(rows) != len(symbols) or {row["ticker"] for row in rows} != set(symbols):
            raise ValueError(f"Forecast universe differs for {session}")
        before = len(actual)
        for row in rows:
            symbol = row["ticker"]
            feature = gold.loc[(symbol, pd.Timestamp(session, tz="UTC"))]
            label = gold.loc[(symbol, pd.Timestamp(target, tz="UTC"))]
            if any(row[key] != feature[key] for key in ("event_id", "quality_run_id")) or (
                _time(payload["captured_at"]) < feature["as_of_time"]
            ):
                raise ValueError(f"Forecast Gold provenance differs for {symbol} {session}")
            if session not in actions[symbol]["eligible_feature_sessions"] or (
                session not in timely[symbol]["eligible_feature_sessions"]
                or target not in timely[symbol]["eligible_feature_sessions"]
            ):
                exclusions.append({"ticker": symbol, "session": session})
                continue
            actual.append(float(np.log(label["close"] / feature["close"])))
            forecasts["candidate"].append(row["forecast"])
            for name in BASELINE_NAMES:
                forecasts[name].append(row["baselines"][name])
        if len(actual) > before:
            scored_dates.append(target)
    if not all(np.isfinite(values).all() for values in [actual, *forecasts.values()]):
        raise ValueError("Scoring requires finite returns")
    metrics = {name: _metrics(actual, values) for name, values in forecasts.items()} if actual else {}
    return {
        "schema": "p3-prospective-report-v1", "model_version": metadata["version"],
        "training_manifest_sha256": metadata["dataset_fingerprint_sha256"],
        "protocol_sha256": digest, "protocol_frozen_at": protocol["frozen_at"],
        "window": window, "policy_decision_id": protocol["policy_decision_id"],
        "thresholds_decision_id": protocol["thresholds_decision_id"],
        "scored_target_sessions": scored_dates, "metrics": metrics,
        "missing_predictions": missing_predictions, "excluded_rows": exclusions,
        "forecast_sha256_by_session": forecast_digests,
        "label_manifest_sha256": manifest["fingerprint_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "capture", "score"))
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--session", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--actions-dir", type=Path)
    args = parser.parse_args()
    registry = ResearchRegistry(args.registry)
    metadata, status, _ = registry.inspect(args.version)
    if status["state"] != "validated":
        parser.error("Prospective confirmation requires a validated candidate")
    policy = load_owner_policy()
    if not policy["prospective"]["numeric_rmse_limit_approved"]:
        parser.error("Prospective thresholds require an owner decision before freeze")
    path = args.directory / "protocol.json"
    if args.command == "freeze":
        freeze_window(path, metadata, policy, datetime.now(timezone.utc))
        return
    if not args.manifest or (args.command == "capture" and not args.session) or (
        args.command == "score" and not args.actions_dir
    ):
        parser.error("Capture needs a manifest and session. Score needs a manifest and actions directory.")
    protocol, digest = _read(path)
    if protocol["schema"] != "p3-prospective-window-v1" or protocol["candidate"] != _binding(metadata) or (
        protocol["policy_decision_id"] != policy["decision_id"]
        or protocol["thresholds_decision_id"] != policy["thresholds_approval"]["decision_id"]
    ) or protocol["window"] != _window(_time(protocol["frozen_at"]),
                                     policy["prospective"]["minimum_new_labeled_target_sessions"]):
        raise ValueError("Confirmation protocol differs from the candidate or the approved window")
    if args.command == "capture":
        capture(args, registry, metadata, protocol, digest)
    else:
        report = score(args, metadata, protocol, digest)
        write_report(args.directory / "report.json", report)
        print(json.dumps({"scored_sessions": len(report["scored_target_sessions"]),
                          "missing_predictions": len(report["missing_predictions"]),
                          "excluded_rows": len(report["excluded_rows"])}, sort_keys=True))


if __name__ == "__main__":
    main()
