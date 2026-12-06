"""Evaluate one-shot user alerts only against current passed YFinance Gold."""

import asyncio
from datetime import datetime, timezone

from loguru import logger

from stock_pipeline.ingestion.market_price.freshness import expected_eod_session


async def evaluate_alerts(pool):
    expected = expected_eod_session(datetime.now(timezone.utc))
    triggered = 0
    async with pool.acquire() as connection, connection.transaction():
        alerts = await connection.fetch("SELECT * FROM public.p5_price_alerts WHERE active AND NOT deleted ORDER BY checked_at NULLS FIRST,id LIMIT 200 FOR UPDATE SKIP LOCKED")
        for alert in alerts:
            await connection.execute("UPDATE public.p5_price_alerts SET checked_at=NOW() WHERE id=$1", alert["id"])
            gold = await connection.fetchrow(
                """SELECT g.event_id,g.quality_run_id,g.close FROM public.market_price_gold_bars g
                   JOIN public.data_quality_runs q ON q.run_id=g.quality_run_id
                   WHERE g.symbol=$1 AND g.source='yfinance' AND g.interval='1d'
                     AND q.status='passed' AND q.finished_at<=NOW() AND g.as_of_time<=NOW()
                     AND (g.event_time_utc AT TIME ZONE 'America/New_York')::date=$2
                   ORDER BY g.bar_version DESC,g.as_of_time DESC LIMIT 1""", alert["ticker"], expected,
            )
            if gold is None:
                continue
            matched = gold["close"] >= alert["price"] if alert["condition"] == "ABOVE" else gold["close"] <= alert["price"]
            if matched:
                await connection.execute("INSERT INTO public.p5_alert_audit(alert_id,user_id,operation,revision,gold_event_id,quality_run_id,observed_price) VALUES($1,$2,'trigger',$3,$4,$5,$6) ON CONFLICT DO NOTHING", alert["id"], alert["user_id"], alert["revision"], gold["event_id"], gold["quality_run_id"], gold["close"])
                await connection.execute("UPDATE public.p5_price_alerts SET active=false,triggered_at=NOW(),updated_at=NOW() WHERE id=$1", alert["id"])
                triggered += 1
    return triggered


async def alert_loop(pool):
    while True:
        try:
            await evaluate_alerts(pool)
        except Exception:
            logger.exception("Price alert evaluation failed")
        await asyncio.sleep(60)
