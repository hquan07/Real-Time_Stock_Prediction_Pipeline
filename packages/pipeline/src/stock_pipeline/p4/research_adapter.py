"""Read-only, fail-closed bridge from P3 research inputs to P4 contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
from math import isfinite
from pathlib import Path
from typing import Callable

import exchange_calendars as xcals
import pandas as pd

from stock_pipeline.ml.corporate_actions import ACTION_SCHEMA, load_owner_policy
from stock_pipeline.ml.gold_reader import load_gold_history
from stock_pipeline.ml.research_dataset import FEATURE_CONTRACT_VERSION
from stock_pipeline.p4.contracts import Forecast, GoldBar, _aware
from stock_pipeline.p4.indicators import MIN_CLEAN_BARS


CALENDAR = "XNYS"


@dataclass(frozen=True)
class ResearchWindow:
    """Validated EOD observations; it cannot authorize a trading decision."""

    bars: tuple[GoldBar, ...]
    availability_cutoff: datetime
    next_session: date
    next_open_at: datetime
    latest_action_observed_at: datetime


def _calendar_window(as_of_session: date) -> tuple[list[date], date, datetime]:
    calendar = xcals.get_calendar(CALENDAR)
    end = pd.Timestamp(as_of_session)
    if not calendar.is_session(end):
        raise ValueError("As-of date is not an XNYS session")
    first = end - pd.Timedelta(days=MIN_CLEAN_BARS * 3)
    sessions = calendar.sessions_in_range(first, end)
    if len(sessions) < MIN_CLEAN_BARS:
        raise ValueError("XNYS calendar cannot cover the indicator window")
    next_session = calendar.next_session(end)
    return (
        [session.date() for session in sessions[-MIN_CLEAN_BARS:]],
        next_session.date(),
        calendar.session_open(next_session).to_pydatetime(),
    )


def _action_observed_at(
    path: Path, *, bar: GoldBar, cutoff: datetime, next_open: datetime,
    policy_version: str, expected_symbols: set[str] | None = None,
) -> datetime:
    if not path.is_file():
        raise ValueError(f"Missing action snapshot for {bar.session}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != ACTION_SCHEMA or (
        payload.get("policy_version") != policy_version
    ) or payload.get("session") != bar.session.isoformat() or (
        payload.get("source") != "yfinance"
    ) or not payload.get("source_library_version"):
        raise ValueError(f"Action snapshot contract mismatch for {bar.session}")
    observed = datetime.fromisoformat(payload["observed_at"])
    _aware(observed, "action observed_at")
    if not bar.available_at <= observed <= cutoff or observed >= next_open:
        raise ValueError(f"Action snapshot was not available before next open for {bar.session}")
    rows = payload.get("rows", [])
    if expected_symbols is not None and (
        not isinstance(rows, list) or len(rows) != len(expected_symbols) or
        {row.get("symbol") for row in rows} != expected_symbols
    ):
        raise ValueError(f"Action snapshot universe mismatch for {bar.session}")
    matches = [row for row in rows if row.get("symbol") == bar.ticker]
    if len(matches) != 1:
        raise ValueError(f"Action snapshot has no unique row for {bar.ticker}")
    row = matches[0]
    if row.get("event_id") != bar.event_id or (
        row.get("quality_run_id") != bar.quality_run_id
    ) or row.get("bar_match_verified") is not True:
        raise ValueError(f"Action snapshot Gold lineage mismatch for {bar.session}")
    dividend, split = float(row["dividend"]), float(row["split_ratio"])
    if not all(isfinite(value) and value >= 0 for value in (dividend, split)):
        raise ValueError(f"Invalid corporate action for {bar.session}")
    if dividend or split:
        raise ValueError(f"P4 raw-price indicator window crosses an action on {bar.session}")
    return observed.astimezone(timezone.utc)


def prepare_research_window(
    frame: pd.DataFrame, *, ticker: str, as_of_session: date,
    availability_cutoff: datetime, action_directory: Path,
    expected_symbols: set[str] | None = None,
) -> ResearchWindow:
    """Validate P3 Gold rows and immutable action files without writing either."""
    _aware(availability_cutoff, "availability_cutoff")
    sessions, next_session, next_open = _calendar_window(as_of_session)
    required = {
        "ticker", "date", "open", "close", "volume", "as_of_time",
        "event_id", "quality_run_id",
    }
    if not required.issubset(frame.columns):
        raise ValueError("P3 Gold frame lacks P4 lineage columns")
    if frame.empty or set(frame["ticker"]) != {ticker}:
        raise ValueError("Gold window contains an unexpected or missing symbol")
    dates = pd.to_datetime(frame["date"], utc=True)
    wanted = frame.loc[dates.dt.date.isin(sessions)].copy()
    wanted["date"] = dates.loc[wanted.index]
    if len(wanted) != MIN_CLEAN_BARS or wanted["date"].dt.date.tolist() != sessions:
        raise ValueError("Gold window is missing, duplicated or out of XNYS order")
    if availability_cutoff >= next_open:
        raise ValueError("Research cutoff must precede next XNYS open")
    calendar = xcals.get_calendar(CALENDAR)
    bars = []
    observed_at = None
    policy_version = load_owner_policy()["version"]
    for index, (_, row) in enumerate(wanted.iterrows()):
        session = sessions[index]
        stamp = pd.Timestamp(row["as_of_time"])
        if stamp.tzinfo is None:
            raise ValueError("Gold availability must have a timezone")
        available_at = stamp.to_pydatetime()
        volume = row["volume"]
        if isinstance(volume, bool) or pd.isna(volume) or int(volume) != volume:
            raise ValueError(f"Gold volume is not an integer for {session}")
        bar = GoldBar(
            ticker=ticker, session=session,
            open_at=calendar.session_open(pd.Timestamp(session)).to_pydatetime(),
            available_at=available_at, open=float(row["open"]),
            close=float(row["close"]), volume=int(volume),
            event_id=str(row["event_id"]).strip(),
            quality_run_id=str(row["quality_run_id"]), action_clean=True,
        )
        following_open = (
            calendar.session_open(pd.Timestamp(sessions[index + 1])).to_pydatetime()
            if index + 1 < len(sessions) else next_open
        )
        if bar.available_at > availability_cutoff or bar.available_at >= following_open:
            raise ValueError(f"Gold was not available before next open for {session}")
        observed_at = _action_observed_at(
            action_directory / f"{session.isoformat()}.json", bar=bar,
            cutoff=availability_cutoff, next_open=following_open,
            policy_version=policy_version, expected_symbols=expected_symbols,
        )
        bars.append(bar)
    return ResearchWindow(
        bars=tuple(bars), availability_cutoff=availability_cutoff,
        next_session=next_session, next_open_at=next_open,
        latest_action_observed_at=observed_at,
    )


def load_research_window(
    *, ticker: str, as_of_session: date, availability_cutoff: datetime,
    action_directory: Path,
) -> ResearchWindow:
    """Read quality-passed P3 Gold and verify every P4 indicator input."""
    _aware(availability_cutoff, "availability_cutoff")
    frame = load_gold_history(
        as_of_session=as_of_session.isoformat(),
        availability_cutoff=availability_cutoff,
        symbols=[ticker], lookback_days=MIN_CLEAN_BARS * 4,
    )
    return prepare_research_window(
        frame, ticker=ticker, as_of_session=as_of_session,
        availability_cutoff=availability_cutoff,
        action_directory=action_directory,
    )


def load_universe_windows(
    *, symbols: list[str], as_of_session: date,
    availability_cutoff: datetime, action_directory: Path,
) -> dict[str, ResearchWindow]:
    """Read and verify the entire named P3 universe at one cutoff."""
    _aware(availability_cutoff, "availability_cutoff")
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("P4 universe must be nonempty and unique")
    frame = load_gold_history(
        as_of_session=as_of_session.isoformat(),
        availability_cutoff=availability_cutoff,
        symbols=symbols, lookback_days=MIN_CLEAN_BARS * 4,
    )
    if set(frame["ticker"]) != set(symbols):
        raise ValueError("P4 Gold universe is incomplete")
    return {
        symbol: prepare_research_window(
            frame.loc[frame["ticker"] == symbol], ticker=symbol,
            as_of_session=as_of_session, availability_cutoff=availability_cutoff,
            action_directory=action_directory,
            expected_symbols=set(symbols),
        ) for symbol in symbols
    }


def adapt_p3_forecast(
    result: dict, *, window: ResearchWindow, returned_at: datetime,
) -> Forecast:
    """Accept only one no-save P3 forecast matching the verified Gold window."""
    _aware(returned_at, "returned_at")
    if result.get("status") != "success" or result.get("predictions_saved") != 0:
        raise ValueError("P3 research inference did not return a no-save result")
    predictions = result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise ValueError("P3 result must contain one forecast")
    item = predictions[0]
    if not window.bars:
        raise ValueError("P4 research window is empty")
    latest = window.bars[-1]
    cutoff = datetime.fromisoformat(item["availability_cutoff"])
    _aware(cutoff, "forecast availability_cutoff")
    if item.get("research_only") is not True or (
        item.get("ticker"), item.get("as_of_session"),
        item.get("gold_event_id"), item.get("quality_run_id"),
    ) != (latest.ticker, latest.session.isoformat(),
          latest.event_id, latest.quality_run_id) or (
        item.get("feature_contract_version") != FEATURE_CONTRACT_VERSION or
        item.get("model_version") != result.get("model_version") or
        cutoff != window.availability_cutoff or returned_at < cutoff or
        returned_at >= window.next_open_at
    ):
        raise ValueError("P3 forecast does not match verified P4 inputs")
    return Forecast(
        ticker=latest.ticker, as_of_session=latest.session,
        target_session=window.next_session, created_at=returned_at,
        data_cutoff=cutoff, predicted_return=float(item["predicted_return"]),
        model_version=item["model_version"],
        feature_version=item["feature_contract_version"],
        dataset_fingerprint_sha256=item["dataset_fingerprint_sha256"],
        code_sha=item["code_sha"], gold_event_id=latest.event_id,
        quality_run_id=latest.quality_run_id,
    )


def load_research_forecast(
    *, window: ResearchWindow, registry_dir: Path | None = None,
    clock: Callable[[], datetime] | None = None,
    inference: Callable[..., dict] | None = None,
) -> Forecast:
    """Call P3 inference in no-save mode; a missing champion fails closed."""
    if not window.bars:
        raise ValueError("P4 research window is empty")
    if inference is None:
        from stock_pipeline.cli.inference import run_inference
        inference = run_inference

    latest = window.bars[-1]
    result = inference(
        tickers=[latest.ticker], save_predictions=False,
        as_of_session=latest.session.isoformat(),
        availability_cutoff=window.availability_cutoff,
        registry_dir=registry_dir,
    )
    returned_at = clock() if clock else datetime.now(timezone.utc)
    return adapt_p3_forecast(result, window=window, returned_at=returned_at)
