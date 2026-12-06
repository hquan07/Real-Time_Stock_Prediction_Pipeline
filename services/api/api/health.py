"""Process liveness and dashboard dependency readiness."""

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from services.redis_cache import redis_client

router = APIRouter()
PROBE_TIMEOUT_SECONDS = 1.0


@router.get("/api/health/live")
@router.get("/api/v1/health/live")
@router.get("/api/health")
@router.get("/health", include_in_schema=False)
def liveness():
    return {"status": "ok", "message": "FastAPI is running"}


async def probe(check, expected):
    try:
        result = await asyncio.wait_for(check(), timeout=PROBE_TIMEOUT_SECONDS)
    except Exception:
        return "unavailable"
    return "ok" if result == expected else "unavailable"


@router.get("/api/health/ready", responses={503: {"description": "PostgreSQL is unavailable"}})
@router.get("/api/v1/health/ready", responses={503: {"description": "PostgreSQL is unavailable"}})
async def readiness(request: Request):
    pool = getattr(request.app.state, "pool", None)

    async def check_postgres():
        return await pool.fetchval("SELECT 1") if pool is not None else None

    postgres, redis = await asyncio.gather(
        probe(check_postgres, 1),
        probe(redis_client.ping, True),
    )
    status = "unavailable" if postgres != "ok" else "degraded" if redis != "ok" else "ok"
    return JSONResponse(
        status_code=503 if status == "unavailable" else 200,
        headers={"Cache-Control": "no-store"},
        content={
            "status": status,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "checks": {"postgres": postgres, "redis": redis},
        },
    )
