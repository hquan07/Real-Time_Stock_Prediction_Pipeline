"""P3 research inference: approved local champion and availability-cutoff Gold."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from stock_pipeline.ml.gold_reader import load_gold_history
from stock_pipeline.ml.research_dataset import (
    FEATURE_COLUMNS, FEATURE_CONTRACT_VERSION, build_as_of_features,
)
from stock_pipeline.ml.research_registry import ResearchRegistry


def load_latest_data(
    tickers: list[str] | None = None, *, as_of_session: str,
    availability_cutoff: datetime,
) -> pd.DataFrame:
    """Compatibility entrypoint; P3 only reads quality-passed P1 Gold."""
    return load_gold_history(
        as_of_session=as_of_session, availability_cutoff=availability_cutoff,
        symbols=tickers,
    )


def run_inference(
    tickers: list[str] | None = None,
    model_type: str | None = None,
    save_predictions: bool = True,
    *,
    as_of_session: str | None = None,
    availability_cutoff: datetime | None = None,
    registry_dir: Path | None = None,
) -> dict:
    """Return lineage-rich research forecasts; persisted predictions await P4."""
    try:
        if save_predictions:
            raise ValueError("P4 publication gate is closed; use research-only no-save mode")
        if not as_of_session or availability_cutoff is None:
            raise ValueError("Explicit as-of session and availability cutoff are required")
        registry = ResearchRegistry(
            registry_dir or Path(os.getenv("P3_MODEL_REGISTRY_DIR", "artifacts/p3-registry"))
        )
        version = registry.champion_version()
        metadata, status, _ = registry.inspect(version)
        if status["state"] != "champion":
            raise ValueError("No approved champion")
        if metadata["feature_contract_version"] != FEATURE_CONTRACT_VERSION or (
            tuple(metadata["features"]) != FEATURE_COLUMNS
        ):
            raise ValueError("Champion feature contract mismatch")
        if model_type and metadata["model_type"] != model_type:
            raise ValueError("Requested model type is not the approved champion")
        selected = tickers or metadata["symbols"]
        if not set(selected).issubset(metadata["symbols"]):
            raise ValueError("Requested ticker is not in champion universe")
        history = load_latest_data(
            selected, as_of_session=as_of_session,
            availability_cutoff=availability_cutoff,
        )
        featured = build_as_of_features(history, as_of_session=as_of_session)
        current = history.loc[history["date"] == pd.Timestamp(as_of_session, tz="UTC")]
        if set(featured["ticker"]) != set(selected) or set(current["ticker"]) != set(selected):
            raise ValueError("Gold is stale or incomplete at as-of session")
        forecasts = []
        for _, row in featured.iterrows():
            symbol = row["ticker"]
            model, _ = registry.load_champion(symbol)
            predicted_return = float(model.predict(pd.DataFrame([row[list(FEATURE_COLUMNS)]]))[0])
            if not np.isfinite(predicted_return):
                raise ValueError("Champion returned a nonfinite prediction")
            gold = current.loc[current["ticker"] == symbol].iloc[0]
            close = float(gold["close"])
            forecasts.append({
                "ticker": symbol,
                "as_of_session": as_of_session,
                "availability_cutoff": availability_cutoff.astimezone(timezone.utc).isoformat(),
                "gold_event_id": gold["event_id"],
                "quality_run_id": gold["quality_run_id"],
                "model_version": version,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "dataset_fingerprint_sha256": metadata["dataset_fingerprint_sha256"],
                "code_sha": metadata["code_sha"],
                "predicted_return": predicted_return,
                "predicted_close": float(close * np.exp(predicted_return)),
                "research_only": True,
            })
        return {"status": "success", "predictions": forecasts,
                "predictions_saved": 0, "model_version": version}
    except Exception as error:
        return {"status": "failed", "error": str(error),
                "predictions": [], "predictions_saved": 0}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--as-of-session", required=True)
    parser.add_argument("--availability-cutoff", required=True,
                        type=datetime.fromisoformat)
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    result = run_inference(
        tickers=args.tickers, save_predictions=False,
        as_of_session=args.as_of_session,
        availability_cutoff=args.availability_cutoff,
        registry_dir=args.registry,
    )
    print(json.dumps(result, sort_keys=True))
    if result["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
