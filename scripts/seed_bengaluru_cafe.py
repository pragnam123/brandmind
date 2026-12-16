"""Seed script for a fictional Bengaluru specialty cafe workspace ('Indiranagar Roasters')."""

from __future__ import annotations

import asyncio
import sys
import uuid

from sqlalchemy import select

from brandmind.auth import create_workspace_with_key
from brandmind.config import get_settings
from brandmind.db.models import Workspace
from brandmind.db.session import create_engine_and_sessionmaker
from brandmind.memory import save_memory
from brandmind.retrieval.ingest import ingest_content

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

CAFE_DOCS = [
    (
        "doc:roastery-story",
        "Chikmagalur Single-Origin Roasting",
        (
            "Indiranagar Roasters sources single-origin Arabica beans from Chikmagalur estates "
            "and roasts weekly in 12kg small batches on 12th Main, Indiranagar."
        ),
    ),
    (
        "doc:signature-menu",
        "Signature Drinks & Cold Brew",
        (
            "Our signature Jaggery Cardamom Cold Brew Tonic is steeped for 18 hours. "
            "House-made oat milk and almond milk are available at zero extra surcharge."
        ),
    ),
    (
        "doc:community-events",
        "Saturday Cupping & Delivery",
        (
            "Every Saturday at 9:00 AM we host a free V60 and AeroPress cupping session. "
            "Local 30-minute courier dispatch covers Indiranagar, Koramangala, and HSR Layout."
        ),
    ),
]


async def seed_cafe() -> None:
    settings = get_settings()
    engine, session_factory = create_engine_and_sessionmaker(settings.database_url)
    try:
        async with session_factory() as db:
            slug = f"indiranagar-roasters-{uuid.uuid4().hex[:6]}"
            existing = (
                await db.execute(select(Workspace).where(Workspace.slug == "indiranagar-roasters"))
            ).scalar_one_or_none()
            if existing is None:
                slug = "indiranagar-roasters"

            ws, api_key = await create_workspace_with_key(
                db, name="Indiranagar Roasters (Bengaluru)", slug=slug, key_name="seed-key"
            )

            chunks_total = 0
            for src, title, text_val in CAFE_DOCS:
                stats = await ingest_content(
                    db,
                    workspace_id=ws.id,
                    source_type="markdown",
                    content=f"# {title}\n\n{text_val}",
                    source=src,
                    title=title,
                )
                chunks_total += stats.chunks_created

            # Seed initial fact + superseding update to showcase memory history
            await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="cafe_hours: Open 8:00 AM to 9:00 PM daily",
                source="seed:initial",
                confidence=0.9,
            )
            await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="fact",
                content="cafe_hours: Open 7:00 AM to 11:00 PM on weekends and 7:30 AM to 10:30 PM weekdays",
                source="seed:owner_update",
                confidence=1.0,
            )
            await save_memory(
                db,
                workspace_id=ws.id,
                memory_type="preference",
                content="brand_voice: Warm, craft-focused, grounded in Bengaluru coffee culture",
                source="seed:brand_guide",
                confidence=1.0,
            )

            print(f"Seeded workspace '{ws.name}' (slug={ws.slug}, id={ws.id})")
            print(f"API Key (save for X-API-Key header / UI): {api_key}")
            print(f"Chunks created: {chunks_total}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed_cafe())
