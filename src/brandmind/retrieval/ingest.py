"""Document ingestion: text, markdown, and URL chunking, embedding, and content-hash dedupe."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.config import get_settings
from brandmind.db.models import Chunk, Document
from brandmind.retrieval.embeddings import Embedder, get_embedder
from brandmind.retrieval.url_fetcher import fetch_url_safely


@dataclass
class IngestStats:
    document_id: uuid.UUID
    source: str
    chunks_created: int
    chunks_deduped: int
    document_deduped: bool


def content_sha256(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_text(text: str, max_words: int = 180, overlap_words: int = 30) -> list[str]:
    """Split text/markdown into overlapping chunks preserving paragraphs where possible."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", (text or "").strip()) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    cur_words: list[str] = []

    for para in paragraphs:
        p_words = para.split()
        if len(p_words) > max_words:
            if cur_words:
                chunks.append(" ".join(cur_words))
                cur_words = cur_words[-overlap_words:] if overlap_words else []
            step = max(1, max_words - overlap_words)
            for idx in range(0, len(p_words), step):
                part = p_words[idx : idx + max_words]
                if part:
                    chunks.append(" ".join(part))
                if idx + max_words >= len(p_words):
                    break
            cur_words = []
            continue

        if cur_words and len(cur_words) + len(p_words) > max_words:
            chunks.append(" ".join(cur_words))
            tail = cur_words[-overlap_words:] if overlap_words else []
            cur_words = tail + p_words
        else:
            cur_words.extend(p_words)

    if cur_words:
        chunks.append(" ".join(cur_words))

    return chunks


async def ingest_content(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    source_type: str,
    content: str | None = None,
    url: str | None = None,
    source: str | None = None,
    title: str = "",
    embedder: Embedder | None = None,
) -> IngestStats:
    """Ingest text, markdown, or URL into workspace-scoped documents and chunks."""
    settings = get_settings()
    if source_type == "url":
        if not url:
            raise ValueError("url is required when source_type='url'")
        final_url, extracted = await fetch_url_safely(
            url,
            timeout_seconds=settings.url_fetch_timeout_seconds,
            max_bytes=settings.url_max_bytes,
            max_redirects=settings.url_max_redirects,
        )
        raw_text = extracted
        resolved_source = source or final_url
    elif source_type in {"text", "markdown"}:
        if not content or not content.strip():
            raise ValueError("content is required for text/markdown ingestion")
        raw_text = content.strip()
        resolved_source = source or f"{source_type}:inline"
    else:
        raise ValueError(f"Unsupported source_type: {source_type!r}")

    doc_hash = content_sha256(raw_text)
    existing_doc = (
        await db.execute(
            select(Document).where(
                Document.workspace_id == workspace_id,
                Document.content_hash == doc_hash,
            )
        )
    ).scalar_one_or_none()
    if existing_doc is not None:
        return IngestStats(
            document_id=existing_doc.id,
            source=existing_doc.source,
            chunks_created=0,
            chunks_deduped=0,
            document_deduped=True,
        )

    doc = Document(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        source=resolved_source,
        source_type=source_type,
        title=title or resolved_source[:120],
        content_hash=doc_hash,
    )
    db.add(doc)
    await db.flush()

    raw_chunks = chunk_text(
        raw_text,
        max_words=settings.chunk_max_words,
        overlap_words=settings.chunk_overlap_words,
    )

    candidate_pairs: list[tuple[int, str, str]] = []
    seen_local: set[str] = set()
    deduped_count = 0
    for idx, c_text in enumerate(raw_chunks):
        c_hash = content_sha256(c_text)
        if c_hash in seen_local:
            deduped_count += 1
            continue
        seen_local.add(c_hash)
        candidate_pairs.append((idx, c_text, c_hash))

    if candidate_pairs:
        existing_hashes = set(
            (
                await db.execute(
                    select(Chunk.content_hash).where(
                        Chunk.workspace_id == workspace_id,
                        Chunk.content_hash.in_([h for _, _, h in candidate_pairs]),
                    )
                )
            )
            .scalars()
            .all()
        )
    else:
        existing_hashes = set()

    to_insert = [(i, t, h) for i, t, h in candidate_pairs if h not in existing_hashes]
    deduped_count += len(candidate_pairs) - len(to_insert)

    if to_insert:
        emb = embedder or get_embedder()
        vectors = emb.embed([t for _, t, _ in to_insert])
        for (idx, c_text, c_hash), vec in zip(to_insert, vectors):
            db.add(
                Chunk(
                    id=uuid.uuid4(),
                    workspace_id=workspace_id,
                    document_id=doc.id,
                    chunk_index=idx,
                    source=resolved_source,
                    content=c_text,
                    content_hash=c_hash,
                    embedding=vec,
                )
            )

    await db.commit()
    return IngestStats(
        document_id=doc.id,
        source=resolved_source,
        chunks_created=len(to_insert),
        chunks_deduped=deduped_count,
        document_deduped=False,
    )
