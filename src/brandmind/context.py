"""Hard token-budgeted context builder with explicit inclusion/drop audit logging."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.config import get_settings
from brandmind.memory import list_memories
from brandmind.retrieval.search import SearchHit, hybrid_search


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimator."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class ContextDecision:
    item_id: str
    kind: str  # "memory" | "chunk"
    tokens: int
    included: bool
    reason: str
    source: str = ""


@dataclass
class BuiltContext:
    memories: list[dict] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)
    total_tokens: int = 0
    token_budget: int = 0
    audit_log: list[ContextDecision] = field(default_factory=list)


async def build_context(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    query: str,
    token_budget: int | None = None,
    top_k_chunks: int = 5,
    use_reranker: bool | None = None,
) -> BuiltContext:
    """Rank memories and retrieved chunks inside a hard token budget and log every decision."""
    budget = token_budget if token_budget is not None else get_settings().context_token_budget
    all_memories = await list_memories(db, workspace_id=workspace_id, include_superseded=True)
    hits: list[SearchHit] = await hybrid_search(
        db,
        workspace_id=workspace_id,
        query=query,
        top_k=top_k_chunks,
        use_reranker=use_reranker,
    )

    audit: list[ContextDecision] = []
    now = datetime.now(UTC)
    ranked_candidates: list[tuple[float, str, dict, int]] = []

    for mem in all_memories:
        line = f"[{mem.memory_type}] {mem.content} (source: {mem.source})"
        tok = estimate_tokens(line)
        if mem.superseded_by is not None:
            audit.append(
                ContextDecision(
                    item_id=str(mem.id),
                    kind="memory",
                    tokens=tok,
                    included=False,
                    reason=f"superseded_by:{mem.superseded_by}",
                    source=mem.source,
                )
            )
            continue

        valid_dt = mem.valid_from if mem.valid_from.tzinfo else mem.valid_from.replace(tzinfo=UTC)
        age_days = max(0.0, (now - valid_dt).total_seconds() / 86400.0)
        recency = 1.0 / (1.0 + age_days / 30.0)
        priority = float(mem.confidence) * 0.7 + recency * 0.3 + 0.25
        ranked_candidates.append(
            (
                priority,
                "memory",
                {
                    "id": str(mem.id),
                    "memory_type": mem.memory_type,
                    "subject_key": mem.subject_key,
                    "content": mem.content,
                    "source": mem.source,
                    "confidence": mem.confidence,
                    "line": line,
                },
                tok,
            )
        )

    max_chunk_score = max((abs(h.score) for h in hits), default=1.0) or 1.0
    for h in hits:
        line = f"[source:{h.source} chunk:{h.chunk_id}] {h.content}"
        tok = estimate_tokens(line)
        norm_score = max(0.0, h.score / max_chunk_score) if max_chunk_score > 0 else 0.0
        ranked_candidates.append(
            (
                norm_score,
                "chunk",
                {
                    "chunk_id": str(h.chunk_id),
                    "source": h.source,
                    "score": h.score,
                    "content": h.content,
                    "line": line,
                },
                tok,
            )
        )

    ranked_candidates.sort(key=lambda item: item[0], reverse=True)

    selected_memories: list[dict] = []
    selected_chunks: list[dict] = []
    used_tokens = 0

    for priority, kind, payload, tok in ranked_candidates:
        item_id = payload["id"] if kind == "memory" else payload["chunk_id"]
        if used_tokens + tok <= budget:
            used_tokens += tok
            if kind == "memory":
                selected_memories.append(payload)
            else:
                selected_chunks.append(payload)
            audit.append(
                ContextDecision(
                    item_id=item_id,
                    kind=kind,
                    tokens=tok,
                    included=True,
                    reason=f"included(priority={priority:.3f})",
                    source=payload["source"],
                )
            )
        else:
            audit.append(
                ContextDecision(
                    item_id=item_id,
                    kind=kind,
                    tokens=tok,
                    included=False,
                    reason=f"exceeds_token_budget(used={used_tokens},need={tok},budget={budget})",
                    source=payload["source"],
                )
            )

    return BuiltContext(
        memories=selected_memories,
        chunks=selected_chunks,
        total_tokens=used_tokens,
        token_budget=budget,
        audit_log=audit,
    )
