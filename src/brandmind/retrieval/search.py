"""Workspace-scoped hybrid search: Postgres full-text + pgvector merged with RRF + cross-encoder."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.config import get_settings
from brandmind.db.models import Chunk
from brandmind.retrieval.embeddings import Embedder, Reranker, get_embedder, get_reranker


@dataclass
class SearchHit:
    chunk_id: uuid.UUID
    source: str
    score: float
    content: str


async def hybrid_search(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    query: str,
    top_k: int = 5,
    use_reranker: bool | None = None,
    search_mode: Literal["vector", "hybrid"] = "hybrid",
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> list[SearchHit]:
    """Run Postgres FTS + pgvector cosine search scoped by workspace_id, merged with RRF."""
    if not query or not query.strip():
        return []

    settings = get_settings()
    apply_rerank = settings.enable_reranker if use_reranker is None else use_reranker
    candidate_limit = max(top_k * 4, 20)

    emb = embedder or get_embedder()
    q_vec = emb.embed([query])[0]

    # 1. pgvector semantic search (strictly scoped by workspace_id)
    vec_stmt = (
        select(Chunk)
        .where(Chunk.workspace_id == workspace_id)
        .order_by(Chunk.embedding.cosine_distance(q_vec))
        .limit(candidate_limit)
    )
    vec_rows = list((await db.execute(vec_stmt)).scalars().all())

    # 2. Postgres full-text search (strictly scoped by workspace_id)
    fts_rows: list[Chunk] = []
    if search_mode == "hybrid":
        ts_query = func.plainto_tsquery("english", query)
        ts_rank = func.ts_rank_cd(Chunk.tsv, ts_query)
        fts_stmt = (
            select(Chunk)
            .where(Chunk.workspace_id == workspace_id, Chunk.tsv.op("@@")(ts_query))
            .order_by(ts_rank.desc())
            .limit(candidate_limit)
        )
        fts_rows = list((await db.execute(fts_stmt)).scalars().all())

    if not vec_rows and not fts_rows:
        return []

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60.0
    rrf_scores: dict[uuid.UUID, float] = {}
    chunk_map: dict[uuid.UUID, Chunk] = {}

    for rank, chunk in enumerate(vec_rows, start=1):
        chunk_map[chunk.id] = chunk
        rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, chunk in enumerate(fts_rows, start=1):
        chunk_map[chunk.id] = chunk
        rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + (1.0 / (rrf_k + rank))

    fused_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    rerank_pool = [chunk_map[cid] for cid in fused_ids[:candidate_limit]]

    # 4. Optional local cross-encoder reranker
    if apply_rerank and rerank_pool:
        rr = reranker or get_reranker()
        ce_scores = rr.rerank(query, [c.content for c in rerank_pool])
        ranked = sorted(
            zip(rerank_pool, ce_scores),
            key=lambda pair: (pair[1], rrf_scores[pair[0].id]),
            reverse=True,
        )
        return [
            SearchHit(
                chunk_id=chunk.id,
                source=chunk.source,
                score=round(float(score), 6),
                content=chunk.content,
            )
            for chunk, score in ranked[:top_k]
        ]

    return [
        SearchHit(
            chunk_id=chunk.id,
            source=chunk.source,
            score=round(rrf_scores[chunk.id], 6),
            content=chunk.content,
        )
        for chunk in rerank_pool[:top_k]
    ]
