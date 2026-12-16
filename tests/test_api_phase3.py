"""Phase 3 tests: FastAPI runs, SSE /runs/{id}/events, approvals, memories CRUD, and UI."""

from __future__ import annotations

import asyncio
import os
import uuid

import httpx
import pytest
from sqlalchemy import text

from brandmind.agent.graph import BrandMindAgentRunner
from brandmind.config import get_settings
from brandmind.db.session import create_engine_and_sessionmaker, get_db
from brandmind.main import create_app


async def _pg_ok(url: str) -> bool:
    engine, _ = create_engine_and_sessionmaker(url)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_phase3_api_runs_sse_approvals_memories_and_ui() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    settings = get_settings()
    if not await _pg_ok(settings.database_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(settings.database_url)
    runner = BrandMindAgentRunner(session_factory, settings=settings)
    app = create_app(runner=runner)

    async def _override_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Static HTML UI served at /
            ui = await client.get("/")
            assert ui.status_code == 200
            assert "BrandMind AI" in ui.text

            # 2. Create workspace & ingest content
            ws_resp = await client.post(
                "/workspaces",
                json={"name": "API Cafe", "slug": f"api-cafe-{uuid.uuid4().hex[:8]}"},
            )
            assert ws_resp.status_code == 201
            api_key = ws_resp.json()["api_key"]
            headers = {"X-API-Key": api_key}

            ing = await client.post(
                "/ingest",
                headers=headers,
                json={
                    "source_type": "text",
                    "content": "Indiranagar cold brew is steeped 18 hours.",
                    "source": "txt:cafe",
                },
            )
            assert ing.status_code == 200

            # 3. POST /runs -> pauses at awaiting_approval
            run_resp = await client.post(
                "/runs",
                headers=headers,
                json={"goal": "Draft instagram post for Indiranagar cold brew metrics", "channel": "instagram"},
            )
            assert run_resp.status_code == 201
            run_body = run_resp.json()
            run_id = run_body["run_id"]
            approval_id = run_body["approval_id"]
            assert run_body["status"] == "awaiting_approval"
            assert approval_id is not None

            # 4. GET /runs/{id}
            detail = await client.get(f"/runs/{run_id}", headers=headers)
            assert detail.status_code == 200
            assert detail.json()["status"] == "awaiting_approval"
            assert len(detail.json()["tool_calls"]) >= 2

            # 5. SSE GET /runs/{id}/events
            sse_resp = await client.get(f"/runs/{run_id}/events", headers=headers)
            assert sse_resp.status_code == 200
            assert "event: step" in sse_resp.text
            assert "event: approval" in sse_resp.text
            assert "event: done" in sse_resp.text

            # 6. POST /approvals/{id} -> approves & completes run
            dec_resp = await client.post(
                f"/approvals/{approval_id}",
                headers=headers,
                json={"approved": True, "reviewer": "tester"},
            )
            assert dec_resp.status_code == 200
            assert dec_resp.json()["status"] == "completed"
            assert dec_resp.json()["outbox_result"]["simulated"] is True

            # 7. GET /memories & DELETE /memories/{id}
            mems_resp = await client.get("/memories", headers=headers)
            assert mems_resp.status_code == 200
            mems = mems_resp.json()["memories"]
            assert len(mems) >= 1

            del_resp = await client.delete(f"/memories/{mems[0]['id']}", headers=headers)
            assert del_resp.status_code == 200
            assert del_resp.json()["deleted"] is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_first_run_on_a_new_database_does_not_deadlock() -> None:
    """LangGraph builds its indexes CONCURRENTLY, which used to wait on this request forever."""
    get_settings.cache_clear()
    settings = get_settings()
    if not await _pg_ok(settings.database_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(settings.database_url)
    app = create_app(runner=BrandMindAgentRunner(session_factory, settings=settings))

    async def _override_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    try:
        async with engine.begin() as conn:
            for table in (
                "checkpoints",
                "checkpoint_blobs",
                "checkpoint_writes",
                "checkpoint_migrations",
            ):
                await conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            ws = await client.post(
                "/workspaces", json={"name": "New", "slug": f"new-{uuid.uuid4().hex[:8]}"}
            )
            run = await asyncio.wait_for(
                client.post(
                    "/runs",
                    headers={"X-API-Key": ws.json()["api_key"]},
                    json={"goal": "First ever run", "channel": "instagram"},
                ),
                timeout=20,
            )
            assert run.status_code == 201
    finally:
        await engine.dispose()
