"""Phase 4 tests: structured JSON logging with run_id and Redis per-workspace rate limiting."""

from __future__ import annotations

import json
import logging
import uuid

import pytest
import redis.asyncio as aioredis
from fastapi import HTTPException

from brandmind.config import get_settings
from brandmind.db.models import Workspace
from brandmind.logging_utils import JsonLogFormatter, log_event, run_id_ctx, workspace_id_ctx
from brandmind.rate_limit import RedisRateLimiter, enforce_rate_limit


def test_structured_json_logger_includes_run_id() -> None:
    formatter = JsonLogFormatter()
    test_logger = logging.getLogger("brandmind.test_json")
    r_tok = run_id_ctx.set("run-abc-123")
    w_tok = workspace_id_ctx.set("ws-xyz-999")
    try:
        record = test_logger.makeRecord(
            name="brandmind.test_json",
            level=logging.INFO,
            fn="test.py",
            lno=10,
            msg="hello_event",
            args=(),
            exc_info=None,
        )
        record.extra_fields = {"step": "plan"}
        parsed = json.loads(formatter.format(record))
        assert parsed["message"] == "hello_event"
        assert parsed["run_id"] == "run-abc-123"
        assert parsed["workspace_id"] == "ws-xyz-999"
        assert parsed["step"] == "plan"

        # Verify helper runs cleanly
        log_event(test_logger, "helper_ok", run_id="r2")
    finally:
        run_id_ctx.reset(r_tok)
        workspace_id_ctx.reset(w_tok)


async def _redis_ok(url: str) -> bool:
    client = aioredis.from_url(url, decode_responses=True)
    try:
        return bool(await client.ping())
    except Exception:  # noqa: BLE001
        return False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_redis_rate_limiter_enforces_workspace_limit() -> None:
    settings = get_settings()
    if not await _redis_ok(settings.redis_url):
        pytest.skip("Redis not running")

    ws_id = str(uuid.uuid4())
    limiter = RedisRateLimiter(settings.redis_url, limit_per_minute=2)
    try:
        ok1, c1 = await limiter.check(ws_id, bucket="test")
        ok2, c2 = await limiter.check(ws_id, bucket="test")
        ok3, c3 = await limiter.check(ws_id, bucket="test")
        assert (ok1, c1) == (True, 1)
        assert (ok2, c2) == (True, 2)
        assert (ok3, c3) == (False, 3)
    finally:
        await limiter.close()


@pytest.mark.asyncio
async def test_enforce_rate_limit_dependency_raises_429(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    if not await _redis_ok(settings.redis_url):
        pytest.skip("Redis not running")

    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    get_settings.cache_clear()
    ws = Workspace(id=uuid.uuid4(), name="RL Cafe", slug=f"rl-{uuid.uuid4().hex[:6]}")
    try:
        await enforce_rate_limit(ws)
        with pytest.raises(HTTPException) as exc_info:
            await enforce_rate_limit(ws)
        assert exc_info.value.status_code == 429
    finally:
        monkeypatch.delenv("RATE_LIMIT_PER_MINUTE", raising=False)
        get_settings.cache_clear()
