"""FastAPI entrypoint for BrandMind (Phase 1-3: retrieval, agent runs, SSE, approvals, memories, UI)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from brandmind.agent.graph import BrandMindAgentRunner
from brandmind.auth import create_workspace_with_key, get_current_workspace
from brandmind.db.models import Approval, Memory, OutboxPost, Run, ToolCall, Workspace
from brandmind.db.session import get_db, get_session_factory
from brandmind.llm import LLMError
from brandmind.logging_utils import configure_logging, log_event
from brandmind.memory import list_memories
from brandmind.rate_limit import enforce_rate_limit
from brandmind.retrieval.ingest import ingest_content
from brandmind.retrieval.search import hybrid_search
from brandmind.retrieval.url_fetcher import UnsafeURLError

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
logger = configure_logging()


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    slug: str = Field(min_length=1, max_length=120)


class WorkspaceCreateResponse(BaseModel):
    workspace_id: uuid.UUID
    slug: str
    api_key: str


class IngestRequest(BaseModel):
    source_type: str = Field(pattern="^(text|markdown|url)$")
    content: str | None = None
    url: str | None = None
    source: str | None = None
    title: str = ""


class IngestResponse(BaseModel):
    document_id: uuid.UUID
    source: str
    chunks_created: int
    chunks_deduped: int
    document_deduped: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool | None = None


class SearchHitResponse(BaseModel):
    chunk_id: uuid.UUID
    source: str
    score: float
    content: str


class SearchResponse(BaseModel):
    results: list[SearchHitResponse]


class RunCreateRequest(BaseModel):
    goal: str = Field(min_length=1)
    channel: str = Field(default="instagram", pattern="^(instagram|linkedin|email|google_search)$")


class RunCreateResponse(BaseModel):
    run_id: uuid.UUID
    status: str
    approval_id: uuid.UUID | None = None
    content_hash: str = ""
    draft_content: str = ""
    flagged_claims: list[dict[str, Any]] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    latency_ms: float = 0.0


class ApprovalDecisionRequest(BaseModel):
    approved: bool
    reviewer: str = Field(default="human", min_length=1, max_length=120)


class MemoryItemResponse(BaseModel):
    id: uuid.UUID
    memory_type: str
    subject_key: str
    content: str
    source: str
    confidence: float
    valid_from: datetime
    superseded_by: uuid.UUID | None


def create_app(runner: BrandMindAgentRunner | None = None) -> FastAPI:
    agent_runner = runner or BrandMindAgentRunner(get_session_factory())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await agent_runner.prepare_checkpointer()
        yield

    app = FastAPI(title="BrandMind AI", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    async def ui_index() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(db: Annotated[AsyncSession, Depends(get_db)]) -> dict[str, str]:
        await db.execute(text("SELECT 1"))
        return {"status": "ready"}

    @app.post("/workspaces", response_model=WorkspaceCreateResponse, status_code=201)
    async def create_workspace(
        req: WorkspaceCreateRequest,
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> WorkspaceCreateResponse:
        ws, raw_key = await create_workspace_with_key(db, name=req.name, slug=req.slug)
        return WorkspaceCreateResponse(workspace_id=ws.id, slug=ws.slug, api_key=raw_key)

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(enforce_rate_limit)])
    async def ingest(
        req: IngestRequest,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> IngestResponse:
        try:
            stats = await ingest_content(
                db,
                workspace_id=workspace.id,
                source_type=req.source_type,
                content=req.content,
                url=req.url,
                source=req.source,
                title=req.title,
            )
        except UnsafeURLError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

        return IngestResponse(
            document_id=stats.document_id,
            source=stats.source,
            chunks_created=stats.chunks_created,
            chunks_deduped=stats.chunks_deduped,
            document_deduped=stats.document_deduped,
        )

    @app.post("/search", response_model=SearchResponse, dependencies=[Depends(enforce_rate_limit)])
    async def search(
        req: SearchRequest,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> SearchResponse:
        hits = await hybrid_search(
            db,
            workspace_id=workspace.id,
            query=req.query,
            top_k=req.top_k,
            use_reranker=req.use_reranker,
        )
        return SearchResponse(
            results=[
                SearchHitResponse(
                    chunk_id=h.chunk_id,
                    source=h.source,
                    score=h.score,
                    content=h.content,
                )
                for h in hits
            ]
        )

    @app.post("/runs", response_model=RunCreateResponse, status_code=201, dependencies=[Depends(enforce_rate_limit)])
    async def start_run_endpoint(
        req: RunCreateRequest,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> RunCreateResponse:
        # End this request's transaction: a run can last minutes and uses its own sessions.
        await db.commit()
        try:
            state = await agent_runner.start_run(
                workspace_id=workspace.id,
                goal=req.goal,
                channel=req.channel,
            )
        except LLMError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
        interrupt_val = (state.get("__interrupt__") or [None])[0]
        payload = interrupt_val.value if interrupt_val is not None else {}
        run_id_str = payload.get("run_id") or state.get("run_id")
        run_uuid = uuid.UUID(run_id_str)
        log_event(
            logger,
            "api_run_paused_or_completed",
            run_id=str(run_uuid),
            workspace_id=str(workspace.id),
            channel=req.channel,
        )

        run_row = (
            await db.execute(select(Run).where(Run.id == run_uuid, Run.workspace_id == workspace.id))
        ).scalar_one()
        app_id = payload.get("approval_id")
        return RunCreateResponse(
            run_id=run_row.id,
            status=run_row.status,
            approval_id=uuid.UUID(app_id) if app_id else None,
            content_hash=payload.get("content_hash", run_row.result_json.get("content_hash", "")),
            draft_content=payload.get("draft_content", run_row.result_json.get("draft_content", "")),
            flagged_claims=payload.get("flagged_claims", run_row.result_json.get("flagged_claims", [])),
            total_cost_usd=run_row.total_cost_usd,
            latency_ms=run_row.latency_ms,
        )

    @app.get("/runs")
    async def list_runs_endpoint(
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> dict[str, Any]:
        rows = list(
            (
                await db.execute(
                    select(Run)
                    .where(Run.workspace_id == workspace.id)
                    .order_by(Run.created_at.desc())
                    .limit(25)
                )
            )
            .scalars()
            .all()
        )
        return {
            "runs": [
                {
                    "id": str(r.id),
                    "goal": r.goal,
                    "status": r.status,
                    "total_cost_usd": r.total_cost_usd,
                    "latency_ms": r.latency_ms,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
        }

    @app.get("/runs/{run_id}")
    async def get_run_endpoint(
        run_id: uuid.UUID,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> dict[str, Any]:
        run_row = (
            await db.execute(select(Run).where(Run.id == run_id, Run.workspace_id == workspace.id))
        ).scalar_one_or_none()
        if run_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

        tool_calls = list(
            (
                await db.execute(
                    select(ToolCall)
                    .where(ToolCall.run_id == run_id, ToolCall.workspace_id == workspace.id)
                    .order_by(ToolCall.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        approvals = list(
            (
                await db.execute(
                    select(Approval)
                    .where(Approval.run_id == run_id, Approval.workspace_id == workspace.id)
                    .order_by(Approval.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        outbox = list(
            (
                await db.execute(
                    select(OutboxPost)
                    .where(OutboxPost.run_id == run_id, OutboxPost.workspace_id == workspace.id)
                    .order_by(OutboxPost.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        return {
            "id": str(run_row.id),
            "workspace_id": str(run_row.workspace_id),
            "goal": run_row.goal,
            "status": run_row.status,
            "total_cost_usd": run_row.total_cost_usd,
            "latency_ms": run_row.latency_ms,
            "result": run_row.result_json,
            "tool_calls": [
                {
                    "id": str(tc.id),
                    "tool_name": tc.tool_name,
                    "status": tc.status,
                    "arguments": tc.arguments_json,
                    "output": tc.output_json,
                    "created_at": tc.created_at.isoformat() if tc.created_at else None,
                }
                for tc in tool_calls
            ],
            "approvals": [
                {
                    "id": str(a.id),
                    "content_hash": a.content_hash,
                    "status": a.status,
                    "reviewer": a.reviewer,
                    "decided_at": a.decided_at.isoformat() if a.decided_at else None,
                }
                for a in approvals
            ],
            "outbox_posts": [
                {
                    "id": str(p.id),
                    "channel": p.channel,
                    "content": p.content,
                    "content_hash": p.content_hash,
                    "idempotency_key": p.idempotency_key,
                    "simulated": p.simulated,
                }
                for p in outbox
            ],
        }

    @app.get("/runs/{run_id}/events")
    async def stream_run_events(
        run_id: uuid.UUID,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> StreamingResponse:
        run_row = (
            await db.execute(select(Run).where(Run.id == run_id, Run.workspace_id == workspace.id))
        ).scalar_one_or_none()
        if run_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

        tool_calls = list(
            (
                await db.execute(
                    select(ToolCall)
                    .where(ToolCall.run_id == run_id, ToolCall.workspace_id == workspace.id)
                    .order_by(ToolCall.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        approvals = list(
            (
                await db.execute(
                    select(Approval)
                    .where(Approval.run_id == run_id, Approval.workspace_id == workspace.id)
                    .order_by(Approval.created_at.asc())
                )
            )
            .scalars()
            .all()
        )

        async def event_stream():
            yield f"event: step\ndata: {json.dumps({'step': 'load_context', 'status': 'ok'})}\n\n"
            await asyncio.sleep(0)
            yield f"event: step\ndata: {json.dumps({'step': 'plan', 'status': 'ok'})}\n\n"
            for tc in tool_calls:
                yield (
                    f"event: tool_call\ndata: "
                    f"{json.dumps({'tool_name': tc.tool_name, 'status': tc.status})}\n\n"
                )
            if run_row.result_json.get("draft_content"):
                yield (
                    f"event: draft\ndata: "
                    f"{json.dumps({'content_hash': run_row.result_json.get('content_hash'), 'flagged_claims': run_row.result_json.get('flagged_claims', [])})}\n\n"
                )
            for app_row in approvals:
                yield (
                    f"event: approval\ndata: "
                    f"{json.dumps({'approval_id': str(app_row.id), 'status': app_row.status})}\n\n"
                )
            yield (
                f"event: done\ndata: "
                f"{json.dumps({'run_id': str(run_row.id), 'status': run_row.status, 'total_cost_usd': run_row.total_cost_usd, 'latency_ms': run_row.latency_ms})}\n\n"
            )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/approvals/{approval_id}")
    async def decide_approval_endpoint(
        approval_id: uuid.UUID,
        req: ApprovalDecisionRequest,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> dict[str, Any]:
        app_row = (
            await db.execute(
                select(Approval).where(
                    Approval.id == approval_id,
                    Approval.workspace_id == workspace.id,
                )
            )
        ).scalar_one_or_none()
        if app_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found")
        if app_row.status != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Approval already decided ({app_row.status})",
            )

        await db.commit()
        final_state = await agent_runner.resume_run(
            run_id=app_row.run_id,
            approved=req.approved,
            reviewer=req.reviewer,
        )
        return {
            "approval_id": str(app_row.id),
            "run_id": str(app_row.run_id),
            "status": final_state.get("status"),
            "approved": final_state.get("approved"),
            "outbox_result": final_state.get("outbox_result", {}),
        }

    @app.get("/memories")
    async def get_memories_endpoint(
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
        include_superseded: bool = Query(default=False),
    ) -> dict[str, list[MemoryItemResponse]]:
        rows = await list_memories(
            db, workspace_id=workspace.id, include_superseded=include_superseded
        )
        return {
            "memories": [
                MemoryItemResponse(
                    id=m.id,
                    memory_type=m.memory_type,
                    subject_key=m.subject_key,
                    content=m.content,
                    source=m.source,
                    confidence=m.confidence,
                    valid_from=m.valid_from,
                    superseded_by=m.superseded_by,
                )
                for m in rows
            ]
        }

    @app.delete("/memories/{memory_id}")
    async def delete_memory_endpoint(
        memory_id: uuid.UUID,
        workspace: Annotated[Workspace, Depends(get_current_workspace)],
        db: Annotated[AsyncSession, Depends(get_db)],
    ) -> dict[str, Any]:
        mem = (
            await db.execute(
                select(Memory).where(Memory.id == memory_id, Memory.workspace_id == workspace.id)
            )
        ).scalar_one_or_none()
        if mem is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
        await db.delete(mem)
        await db.commit()
        return {"deleted": True, "memory_id": str(memory_id)}

    return app


app = create_app()
