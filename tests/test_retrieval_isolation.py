"""Phase 1 tests: chunking/dedupe, Postgres+pgvector hybrid search, reranker toggle, and workspace isolation."""

from __future__ import annotations

import os
import uuid

import httpx
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from brandmind.auth import create_workspace_with_key
from brandmind.config import get_settings
from brandmind.db.models import Chunk
from brandmind.db.session import create_engine_and_sessionmaker, get_db
from brandmind.main import create_app
from brandmind.retrieval.embeddings import DeterministicHashEmbedder, LexicalFallbackReranker
from brandmind.retrieval.ingest import chunk_text, content_sha256, ingest_content
from brandmind.retrieval.search import hybrid_search


def test_chunk_text_and_content_hash_dedupe_unit() -> None:
    para = "Single origin cold brew roasted in Bengaluru with cardamom notes."
    doc = f"{para}\n\n{para}"
    chunks = chunk_text(doc, max_words=15, overlap_words=0)
    assert len(chunks) == 2
    assert content_sha256(chunks[0]) == content_sha256(chunks[1])


async def _pg_available(database_url: str) -> bool:
    engine, _ = create_engine_and_sessionmaker(database_url)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_workspace_isolation_dedupe_and_hybrid_search_postgres() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    db_url = get_settings().database_url
    if not await _pg_available(db_url):
        pytest.skip("PostgreSQL+pgvector not running; start with `docker compose up -d postgres`")

    engine, session_factory = create_engine_and_sessionmaker(db_url)
    embedder = DeterministicHashEmbedder(dim=get_settings().embedding_dim)
    reranker = LexicalFallbackReranker()

    try:
        async with session_factory() as db:
            ws_a, key_a = await create_workspace_with_key(
                db, name="Workspace A", slug=f"ws-a-{uuid.uuid4().hex[:8]}"
            )
            ws_b, key_b = await create_workspace_with_key(
                db, name="Workspace B", slug=f"ws-b-{uuid.uuid4().hex[:8]}"
            )

            # Ingest into Workspace A (with duplicate paragraph to verify chunk-level dedupe)
            secret_a = "Alpha Espresso secret launch code ZEBRA99 for Bengaluru flagship."
            stats_a = await ingest_content(
                db,
                workspace_id=ws_a.id,
                source_type="markdown",
                content=f"# Launch\n\n{secret_a}\n\n{secret_a}",
                source="md:alpha-launch",
                embedder=embedder,
            )
            assert stats_a.chunks_created >= 1

            # Re-ingesting identical document dedupes cleanly
            stats_a_dup = await ingest_content(
                db,
                workspace_id=ws_a.id,
                source_type="markdown",
                content=f"# Launch\n\n{secret_a}\n\n{secret_a}",
                source="md:alpha-launch",
                embedder=embedder,
            )
            assert stats_a_dup.document_deduped is True

            # Ingest unrelated data into Workspace B
            await ingest_content(
                db,
                workspace_id=ws_b.id,
                source_type="text",
                content="Beta Matcha seasonal menu contains ceremonial Uji matcha only.",
                source="txt:beta-menu",
                embedder=embedder,
            )

            # Workspace A finds its own chunk with both reranker on & off
            hits_reranked = await hybrid_search(
                db,
                workspace_id=ws_a.id,
                query="ZEBRA99 Bengaluru flagship",
                top_k=5,
                use_reranker=True,
                embedder=embedder,
                reranker=reranker,
            )
            assert len(hits_reranked) >= 1
            assert hits_reranked[0].source == "md:alpha-launch"
            assert hits_reranked[0].chunk_id is not None
            assert isinstance(hits_reranked[0].score, float)

            hits_no_rerank = await hybrid_search(
                db,
                workspace_id=ws_a.id,
                query="ZEBRA99 Bengaluru flagship",
                top_k=5,
                use_reranker=False,
                embedder=embedder,
            )
            assert len(hits_no_rerank) >= 1
            assert hits_no_rerank[0].source == "md:alpha-launch"

            # CRITICAL: Workspace B must NEVER read Workspace A's data
            leak_check = await hybrid_search(
                db,
                workspace_id=ws_b.id,
                query="ZEBRA99 Alpha Espresso",
                top_k=5,
                use_reranker=True,
                embedder=embedder,
                reranker=reranker,
            )
            assert all("ZEBRA99" not in h.content for h in leak_check)

            # API endpoint isolation check via FastAPI ASGITransport
            app = create_app()

            async def _override_db():
                async with session_factory() as s:
                    yield s

            app.dependency_overrides[get_db] = _override_db
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                r_b = await client.post(
                    "/search",
                    headers={"X-API-Key": key_b},
                    json={"query": "ZEBRA99", "use_reranker": False},
                )
                assert r_b.status_code == 200
                assert all("ZEBRA99" not in item["content"] for item in r_b.json()["results"])

                r_a = await client.post(
                    "/search",
                    headers={"X-API-Key": key_a},
                    json={"query": "ZEBRA99", "use_reranker": True},
                )
                assert r_a.status_code == 200
                assert any("ZEBRA99" in item["content"] for item in r_a.json()["results"])

            count_a = await db.scalar(select(func.count()).select_from(Chunk).where(Chunk.workspace_id == ws_a.id))
            assert count_a >= 1
    finally:
        await engine.dispose()
