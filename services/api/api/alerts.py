"""Persistent private EOD alerts and owner-scoped audit history."""

from decimal import Decimal
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from core.auth import Principal, require_scope
from stock_pipeline.ingestion.fetcher.tickers import get_ticker_list

router = APIRouter()


class NewAlert(BaseModel):
    ticker: str = Field(pattern=r"^[A-Z][A-Z0-9.]{0,11}$")
    condition: Literal["ABOVE", "BELOW"]
    price: Decimal = Field(gt=0, max_digits=20, decimal_places=6, allow_inf_nan=False)
    request_id: UUID


class AlertState(BaseModel):
    active: bool


def pool_for(request):
    pool = getattr(request.app.state, "pool", None)
    if pool is None:
        raise HTTPException(503, "Database unavailable")
    return pool


def serialize(row):
    return jsonable_encoder(dict(row), custom_encoder={Decimal: float})


@router.get("/alerts")
async def list_alerts(request: Request, principal: Principal = Depends(require_scope("alerts:read")),
                      limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    rows = await pool_for(request).fetch(
        "SELECT * FROM public.p5_price_alerts WHERE user_id=$1 AND NOT deleted ORDER BY created_at DESC,id LIMIT $2 OFFSET $3",
        principal.user_id, limit, offset,
    )
    return {"data": [serialize(row) for row in rows], "limit": limit, "offset": offset}


@router.post("/alerts", status_code=201)
async def create_alert(body: NewAlert, request: Request,
                       principal: Principal = Depends(require_scope("alerts:write"))):
    async with pool_for(request).acquire() as connection, connection.transaction():
        # Serialize per owner for both quota and idempotency checks.
        await connection.execute("SELECT pg_advisory_xact_lock(hashtext($1))", f"p5-alert:{principal.user_id}")
        existing = await connection.fetchrow(
            "SELECT * FROM public.p5_price_alerts WHERE user_id=$1 AND request_id=$2",
            principal.user_id, body.request_id,
        )
        if existing:
            if (existing["ticker"], existing["condition"], existing["price"]) != (body.ticker, body.condition, body.price):
                raise HTTPException(409, "Request ID already used with different alert values")
            return {"data": serialize(existing)}
        count = await connection.fetchval("SELECT count(*) FROM public.p5_price_alerts WHERE user_id=$1 AND NOT deleted", principal.user_id)
        if count >= 200:
            raise HTTPException(409, "Alert quota reached")
        if body.ticker not in get_ticker_list():
            raise HTTPException(422, "Ticker is outside the configured EOD universe")
        row = await connection.fetchrow(
            """INSERT INTO public.p5_price_alerts(id,user_id,ticker,condition,price,request_id)
               VALUES($1,$2,$3,$4,$5,$6) RETURNING *""",
            uuid4(), principal.user_id, body.ticker, body.condition, body.price, body.request_id,
        )
        await connection.execute("INSERT INTO public.p5_alert_audit(alert_id,user_id,operation,revision) VALUES($1,$2,'create',1)", row["id"], principal.user_id)
    return {"data": serialize(row)}


@router.patch("/alerts/{alert_id}")
async def update_alert(alert_id: UUID, body: AlertState, request: Request,
                       principal: Principal = Depends(require_scope("alerts:write"))):
    async with pool_for(request).acquire() as connection, connection.transaction():
        previous = await connection.fetchrow("SELECT * FROM public.p5_price_alerts WHERE id=$1 AND user_id=$2 AND NOT deleted FOR UPDATE", alert_id, principal.user_id)
        if previous is None:
            raise HTTPException(404, "Alert not found")
        if previous["active"] == body.active:
            return {"data": serialize(previous)}
        row = await connection.fetchrow("UPDATE public.p5_price_alerts SET active=$3,revision=revision+1,updated_at=NOW(),triggered_at=NULL WHERE id=$1 AND user_id=$2 RETURNING *", alert_id, principal.user_id, body.active)
        await connection.execute("INSERT INTO public.p5_alert_audit(alert_id,user_id,operation,revision) VALUES($1,$2,$3,$4)", alert_id, principal.user_id, "resume" if body.active else "pause", row["revision"])
    return {"data": serialize(row)}


@router.delete("/alerts/{alert_id}")
async def delete_alert(alert_id: UUID, request: Request,
                       principal: Principal = Depends(require_scope("alerts:write"))):
    async with pool_for(request).acquire() as connection, connection.transaction():
        row = await connection.fetchrow("UPDATE public.p5_price_alerts SET deleted=true,active=false,revision=revision+1,updated_at=NOW() WHERE id=$1 AND user_id=$2 AND NOT deleted RETURNING revision", alert_id, principal.user_id)
        if row is None:
            raise HTTPException(404, "Alert not found")
        await connection.execute("INSERT INTO public.p5_alert_audit(alert_id,user_id,operation,revision) VALUES($1,$2,'delete',$3)", alert_id, principal.user_id, row["revision"])
    return {"deleted": True}


@router.get("/alerts/events")
async def alert_events(request: Request, principal: Principal = Depends(require_scope("alerts:read")),
                        limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    rows = await pool_for(request).fetch("SELECT * FROM public.p5_alert_audit WHERE user_id=$1 ORDER BY id DESC LIMIT $2 OFFSET $3", principal.user_id, limit, offset)
    return {"data": [serialize(row) for row in rows], "limit": limit, "offset": offset}
