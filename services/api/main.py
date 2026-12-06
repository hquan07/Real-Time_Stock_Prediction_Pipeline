import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from contextlib import asynccontextmanager
import asyncio
from contextlib import suppress
import time
from uuid import uuid4
from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from api.health import router as health_router
from api.alerts import router as alerts_router
from api.operations import router as operations_router
from api.routes import router
from api.ws import router as ws_router
from core.database import get_db_pool
from services.redis_cache import redis_client
from stock_pipeline.config.settings import cors_origins
from services.alert_evaluator import alert_loop

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Setup Async Database Pool
    app.state.pool = await get_db_pool()
    if app.state.pool:
        logger.info("✅ Async Database Pool created")
    else:
        logger.warning("⚠️ Failed to create Database Pool")

    task = asyncio.create_task(alert_loop(app.state.pool))
    yield
    # Cancel task on shutdown
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    
    # Close resources
    if app.state.pool:
        await app.state.pool.close()
        logger.info("🛑 Database Pool closed")
    await redis_client.close()
    logger.info("🛑 Redis connection closed")

app = FastAPI(
    title="Real-Time Stock Prediction API",
    description="Backend for the React/Vite Dashboard",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS for Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")
app.include_router(router, prefix="/api/v1")
app.include_router(alerts_router, prefix="/api")
app.include_router(alerts_router, prefix="/api/v1")
app.include_router(operations_router, prefix="/api/v1")
app.include_router(ws_router, prefix="/api/ws")
app.include_router(ws_router, prefix="/api/v1/ws")
app.include_router(health_router)


@app.exception_handler(HTTPException)
async def http_error(request: Request, error: HTTPException):
    return JSONResponse(status_code=error.status_code, headers=error.headers,
                        content={"detail": error.detail, "error": {"code": f"HTTP_{error.status_code}",
                                 "request_id": getattr(request.state, "request_id", None)}})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Invalid request",
        "error": {"code": "VALIDATION_ERROR", "request_id": request.state.request_id,
                  "fields": [list(item["loc"]) for item in error.errors()]}})


@app.middleware("http")
async def observe(request: Request, call_next):
    request.state.request_id = uuid4().hex
    started = time.monotonic()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled API request failure id={}", request.state.request_id)
        response = JSONResponse(status_code=503, content={"detail": "Service temporarily unavailable",
            "error": {"code": "SERVICE_UNAVAILABLE", "request_id": request.state.request_id}})
    response.headers["X-Request-ID"] = request.state.request_id
    if request.headers.get("authorization"):
        response.headers["Cache-Control"] = "no-store"
    elapsed = int((time.monotonic() - started) * 1000)
    try:
        bucket = f"p5:http:minute:{int(time.time())//60}"
        async with redis_client.pipeline(transaction=True) as pipe:
            pipe.hincrby("p5:http", "requests", 1)
            pipe.hincrby("p5:http", "errors", int(response.status_code >= 500))
            pipe.hincrby("p5:http", "duration_ms", elapsed)
            pipe.expire("p5:http", 86400)
            pipe.hincrby(bucket, "requests", 1)
            pipe.hincrby(bucket, "errors", int(response.status_code >= 500))
            pipe.expire(bucket, 360)
            await pipe.execute()
    except Exception:
        pass
    route = request.scope.get("route")
    logger.info("api_request id={} route={} method={} status={} duration_ms={} actor={}",
                request.state.request_id, getattr(route, "path", "unmatched"), request.method,
                response.status_code, elapsed, getattr(request.state, "actor", "anonymous"))
    return response

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    logger.info(f"🚀 Starting FastAPI backend on http://{host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=True)
