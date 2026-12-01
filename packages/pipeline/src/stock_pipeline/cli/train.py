"""Retired legacy trainer; use the frozen-Gold P3 candidate workflow."""

from __future__ import annotations

from datetime import datetime, timezone


MESSAGE = (
    "Legacy training is disabled: use p3_create_candidates.py with a frozen "
    "quality-passed Gold manifest; no automatic model activation"
)


def load_training_data(ticker: str | None = None, days: int = 365):
    raise RuntimeError(MESSAGE)


def run_train(
    model_type: str = "random_forest", ticker: str | None = None,
    lookback_days: int = 365, save_model: bool = True,
) -> dict:
    """Fail closed for old Airflow/scripts callers and preserve their API."""
    return {
        "status": "failed", "error": MESSAGE, "model_type": model_type,
        "ticker": ticker, "promotion_eligible": False,
        "start_time": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": 0.0,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="random_forest")
    parser.add_argument("--ticker")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    result = run_train(
        model_type=args.model, ticker=args.ticker,
        lookback_days=args.days, save_model=not args.no_save,
    )
    print(result["error"])
    raise SystemExit(1)


if __name__ == "__main__":
    main()
