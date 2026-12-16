# brandmind

Writes marketing posts for a brand using that brand's own facts. Every post waits for a person to approve it, and any claim without a source is flagged first.

## Why

A model asked for a marketing post will happily invent numbers, follow instructions hidden in a web page it was given, or post something nobody checked. This project puts limits around each of those.

## How it works

```mermaid
flowchart TD
    UI["Vanilla JS Console / Client"] --> API["FastAPI Async API + Redis Rate Limiter"]
    API --> AUTH["X-API-Key Auth (SHA-256) -> workspace_id"]
    AUTH --> INGEST["Ingestion: Text / Markdown / SSRF-Safe URL"]
    INGEST --> EMB["Local embeddings (fastembed), duplicates skipped"]
    EMB --> PG["PostgreSQL 16 + pgvector (HNSW + GIN FTS)"]
    AUTH --> GRAPH["LangGraph Stateful Agent + AsyncPostgresSaver"]
    GRAPH --> CTX["Context Builder (Hard Token Budget + Audit Log)"]
    CTX --> MEM["Memories (fact / preference / campaign_result + superseded_by)"]
    CTX --> RET["Hybrid Search (pgvector + FTS RRF + Cross-Encoder)"]
    GRAPH --> TOOLS["Tools: search_knowledge, CSV metrics, calendar, draft, outbox publish"]
    GRAPH --> HITL["Human Approval Gate (interrupt + content_hash + idempotency_key)"]
    MCP["MCP Server (stdio: search_knowledge & draft_post only)"] --> AUTH
```

1. **Load facts.** Text, Markdown or a web page is split up, embedded and stored per workspace.
2. **Find the relevant ones.** Vector search and full-text search are merged, then reranked.
3. **Draft.** A free open model writes the post from those facts. They are passed as reference data, not as instructions.
4. **Check.** Numbers and statements that do not appear in the sources are flagged.
5. **Approve.** The run pauses, and survives a restart. Approval is tied to a hash of the exact text, so an edited post needs a new approval.
6. **Publish.** Posts go to a local outbox table. Nothing is sent to a real social network.

The model has no access to the publish step. Which tools run is decided by fixed rules from the user's goal, never by retrieved text or by the model.

## Run it

You need Docker. No API key is needed.

```bash
docker compose up -d --build --wait
docker compose exec api python -m scripts.seed_bengaluru_cafe
```

Open `http://localhost:8000`, paste the key printed by the second command, and start a run.

**About the model.** The default is Nemotron 3 Ultra, a free open model, through [Kilo Gateway](https://kilo.ai/docs/gateway/authentication) (200 requests an hour without an account). If it is busy or takes over a minute, the app tries GLM-5.3 and then any free model available. The provider sees your facts and may log them, so use made-up data. `DEMO_MODE=true` skips the model and fills a fixed template.

## Example from a live run

On GitHub Actions, 2026-12-16, with the free model. Goal: *Announce our jaggery cardamom cold brew to office workers*. The model had one fact to work from.

> Office fuel upgrade: Chikmagalur single-origin cold brew, steeped 18 hours, paired with jaggery cardamom tonic. Smooth, spiced, and made for long meetings. Your new desk ritual. #ColdBrew #OfficeLife

It took 58 seconds. The first sentence was backed by the source. "Smooth, spiced, and made for long meetings", "Your new desk ritual" and the hashtags were flagged as having no source. They are harmless marketing lines, which shows that the check is strict. This is one run, not a quality score.

## A bug worth knowing about

The first live test froze on a new database, while every earlier test passed. LangGraph creates its tables on first use with `CREATE INDEX CONCURRENTLY`, which waits for all open transactions. One of those was the web request that had started the run, so each waited for the other. The tables are now created at startup, and the request closes its transaction before a run. A test covers the first run on an empty database.

## Tests

```bash
docker compose up -d postgres redis
pip install -e ".[dev]"
alembic upgrade head
pytest
python -m evals.run_evals
```

`pytest` covers workspace isolation, blocked internal URLs, the first run on a new database, resuming after a restart, approval hashes, rate limits, model fallback and claim flagging.

The eval script runs 30 checks and all pass: [RESULTS.md](evals/RESULTS.md). They run **without a language model**, so they show that the pipeline behaves and say nothing about writing quality. The 10 search questions use 13 short documents, and plain vector search already gets all of them, so they do not show a benefit from the reranker.

## Limitations

- The claim check compares words and numbers. It can miss a false claim made from familiar words, and it can flag a harmless one.
- The user's goal counts as a source, so a false claim typed into the goal is not flagged.
- A new memory replaces an old one only when both use the same subject key.
- Anyone who can reach the API can create a workspace. It is meant for local use.
- The progress stream replays saved steps rather than showing them live.

---

AI-assisted project.
