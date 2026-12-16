"""Phase 2 tests: typed memory superseding, history retention, and hard token-budget context builder."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text

from brandmind.auth import create_workspace_with_key
from brandmind.config import get_settings
from brandmind.context import build_context
from brandmind.db.session import create_engine_and_sessionmaker
from brandmind.memory import list_memories, save_memory
from brandmind.retrieval.embeddings import DeterministicHashEmbedder
from brandmind.retrieval.ingest import ingest_content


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
async def test_contradicting_fact_supersedes_old_and_keeps_history() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    db_url = get_settings().database_url
    if not await _pg_ok(db_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        async with session_factory() as db:
            ws, _ = await create_workspace_with_key(
                db, name="Mem Cafe", slug=f"mem-cafe-{uuid.uuid4().hex[:8]}"
            )
            old_mem, _ = await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="cafe_hours: Open 8am to 8pm daily",
                source="onboarding_doc",
                confidence=0.9,
            )
            new_mem, superseded = await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="cafe_hours: Open 7am to 11pm daily",
                source="owner_update",
                confidence=1.0,
            )

            assert old_mem.id in superseded
            active = await list_memories(db, workspace_id=ws.id, include_superseded=False)
            assert [m.id for m in active] == [new_mem.id]

            history = await list_memories(db, workspace_id=ws.id, include_superseded=True)
            assert len(history) == 2
            old_reloaded = next(m for m in history if m.id == old_mem.id)
            assert old_reloaded.superseded_by == new_mem.id
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_context_builder_hard_token_budget_and_audit_log() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    db_url = get_settings().database_url
    if not await _pg_ok(db_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(db_url)
    embedder = DeterministicHashEmbedder(dim=get_settings().embedding_dim)
    try:
        async with session_factory() as db:
            ws, _ = await create_workspace_with_key(
                db, name="Budget Cafe", slug=f"budget-cafe-{uuid.uuid4().hex[:8]}"
            )
            await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="tagline: Old tagline",
                source="v1",
            )
            await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="tagline: Roasted fresh in Indiranagar every morning",
                source="v2",
            )
            for i in range(4):
                await ingest_content(
                    db,
                    workspace_id=ws.id,
                    source_type="text",
                    content=f"Cold brew campaign guide part {i}: " + ("single origin cardamom roast " * 18),
                    source=f"doc:{i}",
                    embedder=embedder,
                )

            built = await build_context(
                db,
                workspace_id=ws.id,
                query="Indiranagar cold brew roast tagline",
                token_budget=90,
                use_reranker=False,
            )
            assert built.total_tokens <= 90
            reasons = [d.reason for d in built.audit_log]
            assert any(r.startswith("superseded_by:") for r in reasons)
            assert any(r.startswith("exceeds_token_budget") for r in reasons)
            assert any(d.included for d in built.audit_log)
    finally:
        await engine.dispose()
