"""Tests verifying MCP server exposes ONLY search_knowledge and draft_post."""

from __future__ import annotations

import json
import os
import uuid

import pytest
from sqlalchemy import text

from brandmind.auth import create_workspace_with_key
from brandmind.config import get_settings
from brandmind.db.session import create_engine_and_sessionmaker
from brandmind.mcp_server import build_mcp_server
from brandmind.retrieval.embeddings import DeterministicHashEmbedder
from brandmind.retrieval.ingest import ingest_content


@pytest.mark.asyncio
async def test_mcp_exposes_only_search_knowledge_and_draft_post() -> None:
    mcp = build_mcp_server()
    tool_names = {t.name for t in await mcp.list_tools()}
    assert tool_names == {"search_knowledge", "draft_post"}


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
async def test_mcp_tool_execution_against_postgres() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    db_url = get_settings().database_url
    if not await _pg_ok(db_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(db_url)
    embedder = DeterministicHashEmbedder(dim=get_settings().embedding_dim)
    try:
        async with session_factory() as db:
            ws, api_key = await create_workspace_with_key(
                db, name="MCP Cafe", slug=f"mcp-cafe-{uuid.uuid4().hex[:8]}"
            )
            await ingest_content(
                db,
                workspace_id=ws.id,
                source_type="text",
                content="Chikmagalur filter coffee pairs well with butter croissants.",
                source="txt:mcp",
                embedder=embedder,
            )

        mcp = build_mcp_server(session_factory=session_factory)
        search_res = await mcp.call_tool(
            "search_knowledge",
            {"api_key": api_key, "query": "Chikmagalur filter coffee", "use_reranker": False},
        )
        search_text = "".join(
            getattr(part, "text", "") for part in search_res.content
        )
        assert "txt:mcp" in search_text

        draft_res = await mcp.call_tool(
            "draft_post",
            {
                "api_key": api_key,
                "topic": "Morning filter coffee",
                "channel": "instagram",
                "brand_facts": ["Chikmagalur roast"],
            },
        )
        draft_text = "".join(getattr(part, "text", "") for part in draft_res.content)
        parsed = json.loads(draft_text)
        assert len(parsed["content_hash"]) == 64
    finally:
        await engine.dispose()
