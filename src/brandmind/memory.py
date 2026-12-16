"""Workspace-scoped long-term memory with contradiction superseding and audit history."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.db.models import Memory

MemoryType = Literal["fact", "preference", "campaign_result"]
VALID_MEMORY_TYPES = {"fact", "preference", "campaign_result"}


def infer_subject_key(content: str, explicit_key: str = "") -> str:
    """Derive a normalized subject key to detect contradicting updates."""
    if explicit_key and explicit_key.strip():
        return re.sub(r"\s+", "_", explicit_key.strip().lower())[:160]

    # Support "topic: value" or "X is Y" patterns
    if ":" in content:
        prefix = content.split(":", 1)[0].strip().lower()
        if 2 <= len(prefix) <= 60:
            return re.sub(r"[^a-z0-9]+", "_", prefix).strip("_")[:160]

    match = re.match(
        r"^(?:the\s+|our\s+)?([a-z0-9\s]{2,45}?)\s+(?:is|are|opens|closes|costs|target)\b",
        content.strip(),
        re.IGNORECASE,
    )
    if match:
        return re.sub(r"[^a-z0-9]+", "_", match.group(1).strip().lower()).strip("_")[:160]

    return ""


async def save_memory(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    memory_type: MemoryType,
    content: str,
    source: str,
    confidence: float = 1.0,
    subject_key: str = "",
    valid_from: datetime | None = None,
) -> tuple[Memory, list[uuid.UUID]]:
    """Persist a memory and supersede contradicting active facts while preserving history."""
    if memory_type not in VALID_MEMORY_TYPES:
        raise ValueError(f"Unsupported memory_type: {memory_type!r}")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError("confidence must be between 0.0 and 1.0")

    norm_key = infer_subject_key(content, subject_key)
    new_mem = Memory(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        memory_type=memory_type,
        subject_key=norm_key,
        content=content.strip(),
        source=source,
        confidence=confidence,
        valid_from=valid_from or datetime.now(UTC),
        superseded_by=None,
    )
    db.add(new_mem)
    await db.flush()

    superseded_ids: list[uuid.UUID] = []
    if norm_key and memory_type in {"fact", "preference"}:
        stmt = select(Memory).where(
            Memory.workspace_id == workspace_id,
            Memory.memory_type == memory_type,
            Memory.subject_key == norm_key,
            Memory.superseded_by.is_(None),
            Memory.id != new_mem.id,
        )
        prior_rows = list((await db.execute(stmt)).scalars().all())
        for old in prior_rows:
            if old.content.strip().lower() != new_mem.content.strip().lower():
                old.superseded_by = new_mem.id
                superseded_ids.append(old.id)

    await db.commit()
    await db.refresh(new_mem)
    return new_mem, superseded_ids


async def list_memories(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    include_superseded: bool = False,
) -> list[Memory]:
    """Return memories scoped to workspace_id."""
    stmt = select(Memory).where(Memory.workspace_id == workspace_id)
    if not include_superseded:
        stmt = stmt.where(Memory.superseded_by.is_(None))
    stmt = stmt.order_by(Memory.valid_from.desc(), Memory.created_at.desc())
    return list((await db.execute(stmt)).scalars().all())
