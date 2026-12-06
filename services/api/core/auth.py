"""Owner-provisioned bearer identities for the private research dashboard."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from services.redis_cache import redis_client

bearer = HTTPBearer(auto_error=False)
SCOPES = {"portfolio:read", "research:read", "alerts:read", "alerts:write", "ops:read"}


@dataclass(frozen=True)
class Principal:
    user_id: str
    scopes: frozenset[str]


def resolve_token(token: str) -> Principal:
    if not 32 <= len(token) <= 512:
        raise HTTPException(401, "Invalid or expired access token", headers={"WWW-Authenticate": "Bearer"})
    configured = os.getenv("DASHBOARD_PRINCIPALS_FILE")
    if not configured:
        raise HTTPException(503, "Dashboard identities have not been configured")
    try:
        records = json.loads(Path(configured).read_text(encoding="utf-8"))
        if not isinstance(records, dict):
            raise ValueError("Invalid identity map")
        record = records.get(sha256(token.encode()).hexdigest())
        if record is None:
            raise HTTPException(401, "Invalid or expired access token", headers={"WWW-Authenticate": "Bearer"})
        user_id, scopes = record["user_id"], record["scopes"]
        expires = datetime.fromisoformat(record["expires_at"])
        if (not isinstance(user_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,50}", user_id)
                or not isinstance(scopes, list) or not set(scopes).issubset(SCOPES)
                or expires.utcoffset() is None):
            raise ValueError("Invalid identity")
    except HTTPException:
        raise
    except (OSError, ValueError, TypeError, KeyError):
        raise HTTPException(503, "Dashboard identity configuration is unavailable") from None
    if expires <= datetime.now(timezone.utc):
        raise HTTPException(401, "Invalid or expired access token", headers={"WWW-Authenticate": "Bearer"})
    return Principal(user_id, frozenset(scopes))


async def current_principal(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None:
        raise HTTPException(401, "Sign in to access this resource", headers={"WWW-Authenticate": "Bearer"})
    principal = resolve_token(credentials.credentials)
    request.state.actor = principal.user_id
    try:
        count = await redis_client.eval(
            "local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n",
            1, f"p5:requests:{principal.user_id}",
        )
    except Exception:
        raise HTTPException(503, "Access rate control is temporarily unavailable") from None
    if count > 120:
        raise HTTPException(429, "Too many requests", headers={"Retry-After": "60"})
    return principal


def require_scope(scope):
    async def authorize(principal: Principal = Depends(current_principal)):
        if scope not in principal.scopes:
            raise HTTPException(403, "Insufficient access scope")
        return principal
    return authorize
