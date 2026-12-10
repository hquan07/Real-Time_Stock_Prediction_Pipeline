"""Versioned, immutable EOD research contracts for P4."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite
import re


CONTRACT_VERSION = "p4-eod-research-v1"


def _aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


class SignalState(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    NO_SIGNAL = "NO_SIGNAL"


@dataclass(frozen=True)
class GoldBar:
    ticker: str
    session: date
    open_at: datetime
    available_at: datetime
    open: float
    close: float
    volume: int
    event_id: str
    quality_run_id: str
    action_clean: bool

    def __post_init__(self) -> None:
        if not self.ticker or not self.event_id or not self.quality_run_id:
            raise ValueError("Gold bar needs symbol and quality lineage")
        _aware(self.open_at, "open_at")
        _aware(self.available_at, "available_at")
        if self.available_at <= self.open_at:
            raise ValueError("EOD Gold cannot be available before its open")
        _positive(self.open, "open")
        _positive(self.close, "close")
        if isinstance(self.volume, bool) or not isinstance(self.volume, int) or self.volume < 0:
            raise ValueError("Gold volume must be a nonnegative integer")


@dataclass(frozen=True)
class Forecast:
    ticker: str
    as_of_session: date
    target_session: date
    created_at: datetime
    data_cutoff: datetime
    predicted_return: float
    model_version: str
    feature_version: str
    dataset_fingerprint_sha256: str
    code_sha: str
    gold_event_id: str
    quality_run_id: str
    uncertainty: float | None = None
    uncertainty_validated: bool = False

    def __post_init__(self) -> None:
        _aware(self.created_at, "created_at")
        _aware(self.data_cutoff, "data_cutoff")
        if not self.ticker or self.target_session <= self.as_of_session:
            raise ValueError("Forecast needs a symbol and a future target session")
        if self.created_at < self.data_cutoff:
            raise ValueError("Forecast cannot predate its data cutoff")
        if not isfinite(self.predicted_return):
            raise ValueError("Forecast return must be finite")
        if not all((self.model_version, self.feature_version,
                    self.gold_event_id, self.quality_run_id)):
            raise ValueError("Forecast lineage is incomplete")
        if not re.fullmatch(r"[0-9a-f]{64}", self.dataset_fingerprint_sha256) or (
            not re.fullmatch(r"[0-9a-f]{40}", self.code_sha)
        ):
            raise ValueError("Forecast fingerprints are invalid")
        if self.uncertainty is not None and (
            not isfinite(self.uncertainty) or self.uncertainty < 0
        ):
            raise ValueError("Forecast uncertainty is invalid")
        if self.uncertainty_validated and self.uncertainty is None:
            raise ValueError("Validated uncertainty needs a measured value")


@dataclass(frozen=True)
class IndicatorSnapshot:
    ticker: str
    as_of_session: date
    gold_event_id: str
    rsi_14: float
    macd_histogram: float

    def __post_init__(self) -> None:
        if not self.ticker or not self.gold_event_id or not isfinite(self.rsi_14) or not (
            0 <= self.rsi_14 <= 100
        ) or not isfinite(self.macd_histogram):
            raise ValueError("Invalid indicator snapshot")


@dataclass(frozen=True)
class MarketContext:
    ticker: str
    as_of_session: date
    gold_event_id: str
    quality_run_id: str
    decision_at: datetime
    next_session: date
    next_open_at: datetime
    gold_available_at: datetime
    action_observed_at: datetime | None
    features_complete: bool
    action_window_clean: bool
    model_current: bool
    in_distribution: bool
    risk_allowed: bool

    def __post_init__(self) -> None:
        for name in ("decision_at", "next_open_at", "gold_available_at"):
            _aware(getattr(self, name), name)
        if self.action_observed_at is not None:
            _aware(self.action_observed_at, "action_observed_at")
        if not all((self.ticker, self.gold_event_id, self.quality_run_id)) or (
            self.next_session <= self.as_of_session
        ):
            raise ValueError("Market context needs symbol and next session")


@dataclass(frozen=True)
class RuleConfig:
    version: str
    min_abs_return: float
    buy_rsi_max: float
    sell_rsi_min: float

    def __post_init__(self) -> None:
        if not self.version or not isfinite(self.min_abs_return) or (
            self.min_abs_return <= 0
        ) or not all(isfinite(x) and 0 <= x <= 100 for x in (
            self.buy_rsi_max, self.sell_rsi_min,
        )):
            raise ValueError("Explicit research rule thresholds are required")


@dataclass(frozen=True)
class Decision:
    ticker: str
    as_of_session: date
    target_session: date
    signal_time: datetime
    data_cutoff: datetime | None
    state: SignalState
    reason_code: str
    rule_version: str
    model_version: str | None
    feature_version: str | None
    dataset_fingerprint_sha256: str | None
    code_sha: str | None
    gold_event_id: str | None
    quality_run_id: str | None
    predicted_return: float | None
    uncertainty: float | None
    uncertainty_validated: bool
    confidence: float | None
    eligible_fill_session: date | None
    research_only: bool = True

    def __post_init__(self) -> None:
        _aware(self.signal_time, "signal_time")
        if self.data_cutoff is not None:
            _aware(self.data_cutoff, "data_cutoff")
        if not isinstance(self.state, SignalState) or not self.reason_code or (
            not self.research_only or not self.ticker or not self.rule_version
        ) or self.target_session <= self.as_of_session:
            raise ValueError("P4 initial decision must be research-only")
        if self.data_cutoff is not None and self.data_cutoff > self.signal_time:
            raise ValueError("Decision cannot predate its data cutoff")
        if self.predicted_return is not None and not isfinite(self.predicted_return):
            raise ValueError("Decision return must be finite")
        if self.state in {SignalState.BUY, SignalState.SELL} and (
            self.eligible_fill_session != self.target_session or not all((
                self.data_cutoff, self.model_version, self.feature_version,
                self.dataset_fingerprint_sha256, self.code_sha,
                self.gold_event_id, self.quality_run_id,
            )) or self.predicted_return is None
        ):
            raise ValueError("Directional decision needs future fill and forecast lineage")
        if self.state in {SignalState.HOLD, SignalState.NO_SIGNAL} and (
            self.eligible_fill_session is not None
        ):
            raise ValueError("Non-directional decision cannot request a fill")
        if self.confidence is not None:
            raise ValueError("P4 research v1 has no approved confidence mapping")
