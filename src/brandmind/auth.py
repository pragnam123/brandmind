"""API key hashing and workspace-scoped authentication."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.db.models import ApiKey, Workspace
from brandmind.db.session import get_db


def hash_api_key(raw_key: str) -> str:
    """Return SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str]:
    """Generate a new plaintext API key and its stored SHA-256 hash."""
    raw = f"bm_{secrets.token_urlsafe(32)}"
    return raw, hash_api_key(raw)


async def create_workspace_with_key(
    db: AsyncSession,
    *,
    name: str,
    slug: str,
    key_name: str = "default",
) -> tuple[Workspace, str]:
    """Create a workspace and return (workspace, plaintext_api_key)."""
    ws = Workspace(id=uuid.uuid4(), name=name, slug=slug)
    db.add(ws)
    await db.flush()
    raw_key, digest = generate_api_key()
    key = ApiKey(id=uuid.uuid4(), workspace_id=ws.id, key_hash=digest, name=key_name, is_active=True)
    db.add(key)
    await db.commit()
    await db.refresh(ws)
    return ws, raw_key


async def get_current_workspace(
    db: Annotated[AsyncSession, Depends(get_db)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> Workspace:
    """Resolve and validate the caller's workspace from X-API-Key."""
    if not x_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing X-API-Key header")

    digest = hash_api_key(x_api_key)
    stmt = (
        select(Workspace)
        .join(ApiKey, ApiKey.workspace_id == Workspace.id)
        .where(ApiKey.key_hash == digest, ApiKey.is_active.is_(True))
    )
    res = await db.execute(stmt)
    ws = res.scalar_one_or_none()
    if ws is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or inactive API key")
    return ws
