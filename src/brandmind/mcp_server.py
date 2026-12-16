"""MCP server exposing ONLY search_knowledge and draft_post."""

from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from sqlalchemy import select

from brandmind.auth import hash_api_key
from brandmind.db.models import ApiKey, Workspace
from brandmind.db.session import get_session_factory
from brandmind.tools import (
    DraftPostInput,
    SearchKnowledgeInput,
    tool_draft_post,
    tool_search_knowledge,
)


def build_mcp_server(session_factory: Any = None) -> MCPServer:
    mcp = MCPServer("brandmind")
    sf = session_factory or get_session_factory()

    async def _resolve_ws(api_key: str) -> Any:
        digest = hash_api_key(api_key)
        async with sf() as db:
            ws = (
                await db.execute(
                    select(Workspace)
                    .join(ApiKey, ApiKey.workspace_id == Workspace.id)
                    .where(ApiKey.key_hash == digest, ApiKey.is_active.is_(True))
                )
            ).scalar_one_or_none()
            if ws is None:
                raise ValueError("Invalid or inactive BrandMind API key")
            return ws.id

    @mcp.tool()
    async def search_knowledge(
        api_key: str,
        query: str,
        top_k: int = 5,
        use_reranker: bool | None = None,
    ) -> dict[str, Any]:
        """Hybrid search workspace knowledge (Postgres FTS + pgvector + optional reranker)."""
        ws_id = await _resolve_ws(api_key)
        async with sf() as db:
            return await tool_search_knowledge(
                db,
                workspace_id=ws_id,
                run_id=None,
                args=SearchKnowledgeInput(query=query, top_k=top_k, use_reranker=use_reranker),
            )

    @mcp.tool()
    async def draft_post(
        api_key: str,
        topic: str,
        channel: Literal["instagram", "linkedin", "email", "google_search"] = "instagram",
        brand_facts: list[str] | None = None,
        metrics_summary: str = "",
    ) -> dict[str, Any]:
        """Draft a marketing post and return its SHA-256 content_hash (never publishes)."""
        ws_id = await _resolve_ws(api_key)
        async with sf() as db:
            return await tool_draft_post(
                db,
                workspace_id=ws_id,
                run_id=None,
                args=DraftPostInput(
                    channel=channel,
                    topic=topic,
                    brand_facts=brand_facts or [],
                    metrics_summary=metrics_summary,
                ),
            )

    return mcp


mcp_server = build_mcp_server()

if __name__ == "__main__":
    mcp_server.run(transport="stdio")
