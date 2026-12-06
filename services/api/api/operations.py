"""Private operational snapshot with explicit missing-evidence states."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse

from core.auth import Principal, require_scope
from api.alerts import pool_for
from services.redis_cache import redis_client
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list
from stock_pipeline.ingestion.market_price.freshness import expected_eod_session

router = APIRouter()


def stream_telemetry(now):
    try:
        directory = Path(os.getenv("P5_BACKUP_STATUS_FILE", "/app/ops/backup-status.json")).parent
        payload = json.loads((directory/"stream-status.json").read_text())
        stamp = datetime.fromisoformat(payload["checked_at"])
        if not isinstance(payload["metrics"]["alerts"], list):
            raise ValueError("Invalid stream telemetry")
        if stamp.utcoffset() is None or not 0 <= (now-stamp).total_seconds() <= 180:
            raise ValueError("Stale telemetry")
        return payload
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "unknown", "metrics": {"alerts": ["stream_telemetry_stale_or_missing"]}}


@router.get("/operations")
async def operations(request: Request, principal: Principal = Depends(require_scope("ops:read"))):
    now = datetime.now(timezone.utc)
    expected = expected_eod_session(now)
    symbols = get_ticker_list()
    pool = pool_for(request)
    rows = await pool.fetch("""SELECT g.symbol,max((g.event_time_utc AT TIME ZONE 'America/New_York')::date) AS session
        FROM market_price_gold_bars g JOIN data_quality_runs q ON q.run_id=g.quality_run_id
        WHERE g.source='yfinance' AND g.interval='1d' AND q.status='passed' AND g.symbol=ANY($1::text[])
          AND g.as_of_time<=NOW() AND q.finished_at<=NOW() GROUP BY g.symbol""", symbols)
    available = {row["symbol"]: row["session"] for row in rows}
    missing = [symbol for symbol in symbols if available.get(symbol) != expected]
    stage = await pool.fetchval("SELECT count(*) FROM market_price_stream_stage")
    pending_dlq = await pool.fetchval("SELECT count(*) FROM market_price_outbox WHERE topic='market_price_dlq' AND sent_at IS NULL")
    stream = await pool.fetchval("""SELECT count(DISTINCT symbol) FROM market_price_stream_bars
        WHERE source='yfinance' AND symbol=ANY($1::text[]) AND
        (event_time_utc AT TIME ZONE 'America/New_York')::date=$2""", symbols, expected)
    alerts = [{"code": "model_release_pending", "severity": "warning", "owner": "ml-owner"}]
    telemetry = stream_telemetry(now)
    alerts.extend({"code": code, "severity": "critical", "owner": "data-engineering"}
                  for code in telemetry["metrics"]["alerts"])
    if missing:
        alerts.append({"code": "eod_gold_incomplete", "severity": "critical", "owner": "data-engineering"})
    if stage or stream != len(symbols):
        alerts.append({"code": "stream_materialization_pending", "severity": "critical", "owner": "data-engineering"})
    if pending_dlq:
        alerts.append({"code": "dlq_delivery_pending", "severity": "critical", "owner": "data-engineering"})
    backup = {"status": "unknown"}
    try:
        async with redis_client.pipeline(transaction=False) as pipe:
            for minute in range(int(time.time())//60-4, int(time.time())//60+1):
                pipe.hgetall(f"p5:http:minute:{minute}")
            buckets = await pipe.execute()
        requests = sum(int(bucket.get("requests", 0)) for bucket in buckets)
        errors = sum(int(bucket.get("errors", 0)) for bucket in buckets)
        api_health = {"requests": requests, "errors": errors, "window": "current and previous four minute buckets"}
        if requests >= 100 and errors / requests > 0.01:
            alerts.append({"code": "api_error_ratio_high", "severity": "critical", "owner": "platform-owner"})
    except Exception:
        api_health = {"status": "unknown"}
        alerts.append({"code": "api_metrics_unavailable", "severity": "warning", "owner": "platform-owner"})
    try:
        report = json.loads(Path(os.getenv("P5_BACKUP_STATUS_FILE", "/app/ops/backup-status.json")).read_text())
        stamp = datetime.fromisoformat(report["completed_at"])
        if stamp.utcoffset() is None or not 0 <= (now-stamp).total_seconds() <= 86400 or report["restore_verified"] is not True:
            raise ValueError("Backup evidence is stale or unverified")
        backup = {"status": "verified", "completed_at": stamp.isoformat(), "restore_seconds": report["restore_seconds"]}
    except (OSError, KeyError, ValueError, TypeError):
        alerts.append({"code": "database_backup_unverified", "severity": "critical", "owner": "platform-owner"})
    for alert in alerts:
        alert["runbook"] = "docs/p5-operations.md#incident-response"
    return {"checked_at": now.isoformat(), "expected_eod_session": expected.isoformat(),
            "gold": {"source": "yfinance", "tier": "gold", "required_symbols": symbols,
                     "missing_or_stale_symbols": missing, "quality": "passed" if not missing else "incomplete"},
            "stream": {"materialized_symbols": stream, "pending_stage": stage, "pending_dlq": pending_dlq},
            "backup": backup, "api": api_health, "telemetry": telemetry, "alerts": alerts, "research_only": True}


@router.get("/metrics", response_class=PlainTextResponse)
async def metrics(principal: Principal = Depends(require_scope("ops:read"))):
    values = await redis_client.hgetall("p5:http")
    return "\n".join([
        "# TYPE stock_api_requests_total counter", f"stock_api_requests_total {int(values.get('requests',0))}",
        "# TYPE stock_api_errors_total counter", f"stock_api_errors_total {int(values.get('errors',0))}",
        "# TYPE stock_api_request_duration_seconds_total counter",
        f"stock_api_request_duration_seconds_total {int(values.get('duration_ms',0))/1000}", "",
    ])
