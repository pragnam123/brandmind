"""Async SQLAlchemy 2 session management."""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from brandmind.config import get_settings


def create_engine_and_sessionmaker(database_url: str | None = None):
    url = database_url or get_settings().database_url
    engine = create_async_engine(url, future=True, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, session_factory


_engine, _session_factory = create_engine_and_sessionmaker()


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    return _session_factory


async def get_db() -> AsyncIterator[AsyncSession]:
    async with _session_factory() as session:
        yield session
