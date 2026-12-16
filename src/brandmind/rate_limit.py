"""Redis-backed fixed-window rate limiter scoped by workspace_id."""

from __future__ import annotations

import logging
import time
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import Depends, HTTPException, status
from redis.exceptions import RedisError

from brandmind.auth import get_current_workspace
from brandmind.config import get_settings
from brandmind.db.models import Workspace
from brandmind.logging_utils import log_event

logger = logging.getLogger("brandmind")


class RedisRateLimiter:
    """Workspace-scoped fixed-window rate limiter using Redis INCR + EXPIRE."""

    def __init__(self, redis_url: str, limit_per_minute: int = 60) -> None:
        self.redis_url = redis_url
        self.limit_per_minute = limit_per_minute
        self._client: aioredis.Redis | None = None

    def _get_client(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._client

    async def check(self, workspace_id: str, bucket: str = "api") -> tuple[bool, int]:
        """Return (allowed, current_count) for the current 60s window."""
        window = int(time.time() // 60)
        key = f"brandmind:rl:{bucket}:{workspace_id}:{window}"
        client = self._get_client()
        count = await client.incr(key)
        if count == 1:
            await client.expire(key, 65)
        return count <= self.limit_per_minute, int(count)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


async def enforce_rate_limit(
    workspace: Annotated[Workspace, Depends(get_current_workspace)],
) -> None:
    """FastAPI dependency enforcing Redis per-workspace rate limits."""
    settings = get_settings()
    if settings.rate_limit_per_minute <= 0:
        return

    limiter = RedisRateLimiter(settings.redis_url, limit_per_minute=settings.rate_limit_per_minute)
    try:
        allowed, count = await limiter.check(str(workspace.id))
    except RedisError as exc:
        log_event(
            logger,
            "rate_limiter_redis_unavailable",
            workspace_id=str(workspace.id),
            error=str(exc),
        )
        return
    finally:
        await limiter.close()

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({count}/{settings.rate_limit_per_minute} requests/min)",
        )
