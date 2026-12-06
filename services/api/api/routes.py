from datetime import datetime, timezone
import re

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from core.auth import Principal, current_principal, require_scope
from loguru import logger
import pandas as pd
from stock_pipeline.ingestion.market_price.freshness import eod_is_stale
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list

from services.data_service import fetch_stock_data
from services.redis_cache import get_cached_data, set_cached_data


router = APIRouter()


@router.get("/session")
async def session(principal: Principal = Depends(current_principal)):
    return {"user_id": principal.user_id, "scopes": sorted(principal.scopes)}


def _as_utc(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _base_meta(**extra) -> dict:
    return {
        "source": None,
        "as_of": None,
        "timezone": "UTC",
        "exchange_timezone": "America/New_York",
        "market_status": "unknown",
        "stale": None,
        **extra,
    }


def _market_status() -> str:
    try:
        import exchange_calendars as xcals

        now = pd.Timestamp.now(tz="UTC")
        calendar = xcals.get_calendar("XNYS")
        return "open" if calendar.is_open_on_minute(now, ignore_breaks=True) else "closed"
    except Exception as exc:
        logger.warning(f"Could not calculate market status: {exc}")
        return "unknown"


@router.get("/tickers")
async def get_active_tickers(request: Request):
    pool = getattr(request.app.state, "pool", None)
    if not pool:
        raise HTTPException(status_code=503, detail="Database unavailable")

    symbols = get_ticker_list()
    cache_key = "api:tickers:universe:v3:"+",".join(symbols)
    cached = await get_cached_data(cache_key)
    if cached:
        return cached

    try:
        query = "SELECT ticker, long_name FROM companies WHERE ticker=ANY($1::text[])"
        async with pool.acquire() as connection:
            records = await connection.fetch(query, symbols)
        names = {row["ticker"]: row["long_name"] for row in records}
        result = {
            "data": [
                {"label": f"{names.get(symbol) or symbol} ({symbol})", "value": symbol}
                for symbol in symbols
            ],
            "meta": _base_meta(source="configured-eod-universe", market_status=_market_status()),
        }
        await set_cached_data(cache_key, result, expire=3600)
        return result
    except Exception as exc:
        logger.error(f"Failed to fetch tickers: {exc}")
        raise HTTPException(status_code=503, detail="Ticker catalog unavailable") from exc


@router.get("/stock/{ticker}")
async def get_stock_data(
    request: Request, ticker: str, period: str = Query("3M", pattern=r"^(1W|1M|3M|6M|1Y)$")
):
    pool = getattr(request.app.state, "pool", None)
    if not pool:
        raise HTTPException(status_code=503, detail="Database unavailable")
    ticker = ticker.upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,11}", ticker):
        raise HTTPException(422, "Invalid ticker")
    cache_key = f"api:stock:v3:{ticker}:{period}"
    cached = await get_cached_data(cache_key)
    if cached:
        cached["meta"]["stale"] = eod_is_stale(_as_utc(cached["meta"]["as_of"]).to_pydatetime())
        cached["meta"]["market_status"] = _market_status()
        cached["meta"]["age_seconds"] = max(0, int((datetime.now(timezone.utc)-_as_utc(cached["meta"]["as_of"]).to_pydatetime()).total_seconds()))
        return cached

    try:
        frame = await fetch_stock_data(pool, ticker, period)
        if frame.empty:
            return {
                "data": [],
                "state": "empty",
                "meta": _base_meta(period=period, market_status=_market_status()),
            }

        latest = frame.iloc[-1]
        as_of = _as_utc(latest["event_time"])
        interval = latest.get("interval") or "1d"
        now = datetime.now(timezone.utc)
        age_seconds = max(0, (now - as_of.to_pydatetime()).total_seconds())
        if interval == "1d":
            try:
                stale = eod_is_stale(as_of.to_pydatetime(), now=now)
            except (ValueError, OverflowError) as exc:
                logger.warning(f"Could not calculate EOD freshness: {exc}")
                stale = None
        else:
            stale = age_seconds > 15 * 60
        ingested_at = latest.get("ingested_at")
        available_at = latest.get("available_at")
        meta = _base_meta(
            source=latest.get("source"),
            as_of=as_of.isoformat(),
            exchange_timezone=latest.get("exchange_timezone") or "America/New_York",
            market_status=_market_status(),
            stale=stale,
            age_seconds=int(age_seconds),
            interval=interval,
            schema_version=int(latest.get("schema_version") or 0),
            ingested_at=_as_utc(ingested_at).isoformat() if pd.notna(ingested_at) else None,
            available_at=_as_utc(available_at).isoformat() if pd.notna(available_at) else None,
            data_tier=latest.get("data_tier"),
            research_only=True,
            period=period,
        )
        serializable = frame.copy()
        for column in ("date", "event_time", "ingested_at", "available_at"):
            if column in serializable:
                serializable[column] = serializable[column].map(
                    lambda value: value.isoformat() if pd.notna(value) else None
                )
        serializable = serializable.astype(object).where(pd.notna(serializable), None)
        result = {"data": serializable.to_dict(orient="records"), "state": "ready", "meta": meta}
        await set_cached_data(cache_key, result, expire=300)
        return result
    except Exception as exc:
        logger.error(f"Failed to fetch stock data: {exc}")
        raise HTTPException(status_code=503, detail="Market data unavailable") from exc


@router.get("/portfolio/{user_id}")
async def get_portfolio(request: Request, user_id: str,
                        principal: Principal = Depends(require_scope("portfolio:read"))):
    if user_id not in ("me", principal.user_id):
        raise HTTPException(403, "Portfolio belongs to another user")
    user_id = principal.user_id
    pool = getattr(request.app.state, "pool", None)
    if not pool:
        raise HTTPException(status_code=503, detail="Database unavailable")
    try:
        query = """
            WITH latest_prices AS (
                SELECT DISTINCT ON (g.symbol) g.symbol AS ticker,g.close AS current_price,g.event_time_utc AS event_time
                FROM market_price_gold_bars g JOIN data_quality_runs q ON q.run_id=g.quality_run_id
                WHERE g.source='yfinance' AND g.interval='1d' AND q.status='passed'
                  AND q.finished_at<=NOW() AND g.as_of_time<=NOW() AND g.event_time_utc<=NOW()
                ORDER BY g.symbol,g.event_time_utc DESC
            )
            SELECT p.ticker, p.shares AS quantity, p.avg_price AS average_price,
                   lp.current_price,
                   lp.event_time AS data_as_of
            FROM portfolio p LEFT JOIN latest_prices lp USING (ticker)
            WHERE p.user_id = $1
        """
        async with pool.acquire() as connection:
            records = await connection.fetch(query, user_id)
        data = []
        timestamps = []
        for row in records:
            item = dict(row)
            quantity = float(item["quantity"])
            average_price = float(item["average_price"])
            current_price = float(item["current_price"]) if item["current_price"] is not None else None
            item.update(
                quantity=quantity,
                average_price=average_price,
                current_price=current_price,
                total_cost=quantity * average_price,
                total_value=quantity * current_price if current_price is not None else None,
                unrealized_pnl=quantity * (current_price - average_price) if current_price is not None else None,
            )
            if item.get("data_as_of") is not None:
                as_of = _as_utc(item["data_as_of"])
                timestamps.append(as_of)
                item["data_as_of"] = as_of.isoformat()
                item["stale"] = eod_is_stale(as_of.to_pydatetime())
            else:
                item["stale"] = True
            data.append(item)

        latest_as_of = max(timestamps).isoformat() if timestamps else None
        return {
            "data": data,
            "state": "ready" if data else "empty",
            "meta": _base_meta(
                source="database" if data else None,
                as_of=latest_as_of,
                market_status=_market_status(),
                research_only=True,
                stale=any(item["stale"] for item in data) if data else None,
            ),
        }
    except Exception as exc:
        logger.error(f"Failed to fetch portfolio: {exc}")
        raise HTTPException(status_code=503, detail="Portfolio unavailable") from exc


@router.get("/predictions/{ticker}")
async def get_predictions(
    request: Request, ticker: str, model: str = Query("random_forest"),
    principal: Principal = Depends(require_scope("research:read"))
):
    return {"data": {"historical": [], "future": []}, "state": "blocked",
            "meta": _base_meta(research_only=True, reason="P3/P4 model release gate is pending",
                               uncertainty_validated=False)}


@router.get("/feature-importance/{ticker}")
async def get_feature_importance(ticker: str, principal: Principal = Depends(require_scope("research:read"))):
    return {"data": [], "state": "blocked", "meta": _base_meta(reason="P3 model release gate is pending", research_only=True)}
