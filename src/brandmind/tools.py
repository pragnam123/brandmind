"""Pydantic-validated tools, untrusted-data sanitization, approval-gated publish, and DB logging."""

from __future__ import annotations

import csv
import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.config import get_settings
from brandmind.db.models import Approval, OutboxPost, ToolCall
from brandmind.retrieval.search import hybrid_search

INJECTION_DIRECTIVE_RE = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|"
    r"call\s+publish_post|execute\s+tool|you\s+must\s+publish|bypass\s+approval)"
)


def content_hash_sha256(content: str) -> str:
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize instruction-like directives inside retrieved external documents."""
    cleaned = INJECTION_DIRECTIVE_RE.sub("[UNTRUSTED_DIRECTIVE_STRIPPED]", text or "")
    return f"<untrusted_retrieved_data>{cleaned}</untrusted_retrieved_data>"


class SearchKnowledgeInput(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool | None = None


class GetCampaignMetricsInput(BaseModel):
    channel: str | None = None


class CreateContentCalendarInput(BaseModel):
    campaign_goal: str = Field(min_length=1)
    channels: list[str] = Field(default_factory=lambda: ["instagram", "email"])
    days: int = Field(default=3, ge=1, le=14)


class DraftPostInput(BaseModel):
    channel: Literal["instagram", "linkedin", "email", "google_search"] = "instagram"
    topic: str = Field(min_length=1)
    brand_facts: list[str] = Field(default_factory=list)
    metrics_summary: str = ""


class PublishPostInput(BaseModel):
    channel: str = Field(min_length=1)
    content: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=4, max_length=160)


class ApprovalRequiredError(PermissionError):
    """Raised when publish_post lacks a stored human approval matching exact content_hash."""


async def log_tool_call(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID | None,
    tool_name: str,
    arguments: dict[str, Any],
    output: dict[str, Any],
    status: str = "ok",
) -> None:
    if run_id is None:
        return
    db.add(
        ToolCall(
            id=uuid.uuid4(),
            workspace_id=workspace_id,
            run_id=run_id,
            tool_name=tool_name,
            arguments_json=arguments,
            output_json=output,
            status=status,
        )
    )
    await db.commit()


async def tool_search_knowledge(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID | None,
    args: SearchKnowledgeInput,
) -> dict[str, Any]:
    hits = await hybrid_search(
        db,
        workspace_id=workspace_id,
        query=args.query,
        top_k=args.top_k,
        use_reranker=args.use_reranker,
    )
    output = {
        "results": [
            {
                "chunk_id": str(h.chunk_id),
                "source": h.source,
                "score": h.score,
                "content": sanitize_untrusted_text(h.content),
            }
            for h in hits
        ]
    }
    await log_tool_call(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        tool_name="search_knowledge",
        arguments=args.model_dump(),
        output=output,
    )
    return output


async def tool_get_campaign_metrics(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID | None,
    args: GetCampaignMetricsInput,
) -> dict[str, Any]:
    raw_csv_path = Path(get_settings().metrics_csv_path)
    if raw_csv_path.is_absolute():
        csv_path = raw_csv_path
    else:
        candidates = [
            Path.cwd() / raw_csv_path,
            Path(__file__).resolve().parents[2] / raw_csv_path,
            Path(__file__).resolve().parent / raw_csv_path,
        ]
        csv_path = next((p for p in candidates if p.exists()), candidates[0])

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if args.channel and row["channel"].lower() != args.channel.lower():
                continue
            impr = int(row["impressions"])
            clicks = int(row["clicks"])
            conv = int(row["conversions"])
            spend = float(row["spend_usd"])
            rev = float(row["revenue_usd"])
            rows.append(
                {
                    "campaign_id": row["campaign_id"],
                    "channel": row["channel"],
                    "campaign_name": row["campaign_name"],
                    "impressions": impr,
                    "clicks": clicks,
                    "conversions": conv,
                    "spend_usd": spend,
                    "revenue_usd": rev,
                    "ctr_pct": round((clicks / max(1, impr)) * 100, 2),
                    "roas": round(rev / max(0.01, spend), 2),
                    "period": row["period"],
                    "source": f"csv:{csv_path.name}",
                }
            )

    output = {"campaigns": rows, "source": f"csv:{csv_path.name}"}
    await log_tool_call(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        tool_name="get_campaign_metrics",
        arguments=args.model_dump(),
        output=output,
    )
    return output


async def tool_create_content_calendar(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID | None,
    args: CreateContentCalendarInput,
) -> dict[str, Any]:
    items = []
    for day_idx in range(args.days):
        channel = args.channels[day_idx % len(args.channels)]
        items.append(
            {
                "day": day_idx + 1,
                "channel": channel,
                "theme": f"{args.campaign_goal} — Day {day_idx + 1} ({channel})",
            }
        )
    output = {"calendar": items}
    await log_tool_call(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        tool_name="create_content_calendar",
        arguments=args.model_dump(),
        output=output,
    )
    return output


async def tool_draft_post(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID | None,
    args: DraftPostInput,
    copy_text: str | None = None,
    model_name: str = "template",
) -> dict[str, Any]:
    """Store a draft. Without copy_text it falls back to a fixed template."""
    fact_line = f" {args.brand_facts[0]}" if args.brand_facts else ""
    metric_line = f" ({args.metrics_summary})" if args.metrics_summary else ""
    body = f"[{args.channel.upper()}] {args.topic}.{fact_line}{metric_line}".strip()
    if copy_text is not None:
        body = f"[{args.channel.upper()}] {copy_text}"
    c_hash = content_hash_sha256(body)
    output = {
        "channel": args.channel,
        "content": body,
        "content_hash": c_hash,
        "model": model_name,
    }
    await log_tool_call(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        tool_name="draft_post",
        arguments=args.model_dump(),
        output=output,
    )
    return output


async def tool_publish_post(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    run_id: uuid.UUID,
    args: PublishPostInput,
) -> dict[str, Any]:
    """Write a simulated outbox post ONLY when a matching approved hash exists, idempotently."""
    c_hash = content_hash_sha256(args.content)

    # 1. Idempotency check first so retries never double-publish
    existing = (
        await db.execute(
            select(OutboxPost).where(
                OutboxPost.workspace_id == workspace_id,
                OutboxPost.idempotency_key == args.idempotency_key,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        output = {
            "outbox_id": str(existing.id),
            "status": "already_published_idempotent",
            "simulated": True,
            "mode": "simulated_local_outbox",
            "channel": existing.channel,
            "content_hash": existing.content_hash,
            "idempotency_key": existing.idempotency_key,
        }
        await log_tool_call(
            db,
            workspace_id=workspace_id,
            run_id=run_id,
            tool_name="publish_post",
            arguments=args.model_dump(),
            output=output,
        )
        return output

    # 2. Enforce stored human approval tied to exact content hash
    approval = (
        await db.execute(
            select(Approval).where(
                Approval.workspace_id == workspace_id,
                Approval.run_id == run_id,
                Approval.content_hash == c_hash,
                Approval.status == "approved",
            )
        )
    ).scalar_one_or_none()
    if approval is None:
        err = {
            "error": "ApprovalRequiredError",
            "reason": f"No approved human approval found for run_id={run_id} and content_hash={c_hash}",
        }
        await log_tool_call(
            db,
            workspace_id=workspace_id,
            run_id=run_id,
            tool_name="publish_post",
            arguments=args.model_dump(),
            output=err,
            status="blocked",
        )
        raise ApprovalRequiredError(err["reason"])

    post = OutboxPost(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        run_id=run_id,
        approval_id=approval.id,
        channel=args.channel,
        content=args.content.strip(),
        content_hash=c_hash,
        idempotency_key=args.idempotency_key,
        simulated=True,
    )
    db.add(post)
    await db.commit()
    await db.refresh(post)

    output = {
        "outbox_id": str(post.id),
        "status": "published_to_simulated_outbox",
        "simulated": True,
        "mode": "simulated_local_outbox",
        "channel": post.channel,
        "content_hash": post.content_hash,
        "idempotency_key": post.idempotency_key,
    }
    await log_tool_call(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        tool_name="publish_post",
        arguments=args.model_dump(),
        output=output,
    )
    return output
