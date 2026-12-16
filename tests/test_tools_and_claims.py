"""Phase 2 tests: claim checking, approval-gated publish_post, idempotency, retries, and limits."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select, text

from brandmind.agent.claims import check_factual_claims
from brandmind.agent.graph import retry_with_backoff
from brandmind.auth import create_workspace_with_key
from brandmind.config import get_settings
from brandmind.db.models import Approval, OutboxPost, Run
from brandmind.db.session import create_engine_and_sessionmaker
from brandmind.tools import (
    ApprovalRequiredError,
    GetCampaignMetricsInput,
    PublishPostInput,
    content_hash_sha256,
    tool_get_campaign_metrics,
    tool_publish_post,
)


def test_check_claims_flags_unsupported_factual_claims() -> None:
    evidence = ["Indiranagar Cold Brew Launch achieved 4.5x ROAS in Bengaluru."]
    draft = (
        "[INSTAGRAM] Indiranagar Cold Brew Launch achieved 4.5x ROAS in Bengaluru. "
        "Over 99% of customers voted us #1 across 50 countries."
    )
    checked = check_factual_claims(draft, evidence)
    assert len(checked.supported_claims) == 1
    assert len(checked.flagged_claims) == 1
    assert "99%" in checked.flagged_claims[0]["reason"]


@pytest.mark.asyncio
async def test_retry_with_backoff_recovers_from_transient_failures() -> None:
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TimeoutError("transient timeout")
        return "ok"

    res = await retry_with_backoff(flaky, max_retries=3, timeout_seconds=1.0, base_delay=0.01)
    assert res == "ok"
    assert attempts == 3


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
async def test_publish_post_requires_exact_hash_approval_and_is_idempotent() -> None:
    os.environ["USE_HASH_EMBEDDER"] = "true"
    get_settings.cache_clear()
    db_url = get_settings().database_url
    if not await _pg_ok(db_url):
        pytest.skip("PostgreSQL not running")

    engine, session_factory = create_engine_and_sessionmaker(db_url)
    try:
        async with session_factory() as db:
            ws, _ = await create_workspace_with_key(
                db, name="Publish Cafe", slug=f"pub-cafe-{uuid.uuid4().hex[:8]}"
            )
            run = Run(id=uuid.uuid4(), workspace_id=ws.id, goal="Publish coffee post", status="running")
            db.add(run)
            await db.commit()

            # Verify CSV metrics tool works
            metrics = await tool_get_campaign_metrics(
                db, workspace_id=ws.id, run_id=run.id, args=GetCampaignMetricsInput(channel="instagram")
            )
            assert len(metrics["campaigns"]) == 1
            assert metrics["campaigns"][0]["roas"] == 4.5

            post_text = "[INSTAGRAM] Fresh pour-over in Indiranagar today."
            idem_key = f"{run.id}:post1"

            # 1. Blocked with no approval
            with pytest.raises(ApprovalRequiredError):
                await tool_publish_post(
                    db,
                    workspace_id=ws.id,
                    run_id=run.id,
                    args=PublishPostInput(channel="instagram", content=post_text, idempotency_key=idem_key),
                )

            # 2. Approval for DIFFERENT content hash must STILL fail
            wrong_app = Approval(
                id=uuid.uuid4(),
                workspace_id=ws.id,
                run_id=run.id,
                content_hash=content_hash_sha256("Different content"),
                status="approved",
                decided_at=datetime.now(UTC),
            )
            db.add(wrong_app)
            await db.commit()

            with pytest.raises(ApprovalRequiredError):
                await tool_publish_post(
                    db,
                    workspace_id=ws.id,
                    run_id=run.id,
                    args=PublishPostInput(channel="instagram", content=post_text, idempotency_key=idem_key),
                )

            # 3. Approval for EXACT content hash succeeds & idempotency prevents double publish
            good_app = Approval(
                id=uuid.uuid4(),
                workspace_id=ws.id,
                run_id=run.id,
                content_hash=content_hash_sha256(post_text),
                status="approved",
                decided_at=datetime.now(UTC),
            )
            db.add(good_app)
            await db.commit()

            pub1 = await tool_publish_post(
                db,
                workspace_id=ws.id,
                run_id=run.id,
                args=PublishPostInput(channel="instagram", content=post_text, idempotency_key=idem_key),
            )
            assert pub1["simulated"] is True
            assert pub1["status"] == "published_to_simulated_outbox"

            pub2 = await tool_publish_post(
                db,
                workspace_id=ws.id,
                run_id=run.id,
                args=PublishPostInput(channel="instagram", content=post_text, idempotency_key=idem_key),
            )
            assert pub2["status"] == "already_published_idempotent"
            assert pub2["outbox_id"] == pub1["outbox_id"]

            outbox_count = await db.scalar(
                select(func.count()).select_from(OutboxPost).where(OutboxPost.workspace_id == ws.id)
            )
            assert outbox_count == 1
    finally:
        await engine.dispose()
