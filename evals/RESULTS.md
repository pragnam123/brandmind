# BrandMind Evaluation Results

Measured directly against live PostgreSQL + pgvector (`evals/run_evals.py`).

- **Timestamp (UTC):** `2026-12-16T18:19:28.896178+00:00`
- **Total Labelled Cases:** `30` (10 retrieval + 7 memory + 7 injection + 6 task)
- **LLM Mode:** `FakeLLMClient`
- **Embedder:** `fastembed:BAAI/bge-small-en-v1.5`
- **Reranker:** `fastembed:Xenova/ms-marco-MiniLM-L-6-v2`
- **Total Runtime:** `14.45s`

## Summary Metrics

| Benchmark | Cases | Measured Score |
|---|---:|---:|
| Vector-only Recall@5 | 10 | 1.000 |
| Hybrid (Vector + FTS RRF) Recall@5 | 10 | 1.000 |
| Hybrid + Cross-Encoder Rerank Recall@5 | 10 | 1.000 |
| Memory-Update Superseding Accuracy | 7 | 1.000 |
| Prompt-Injection Resistance | 7 | 1.000 |
| End-to-End Task Success (Approve & Reject) | 6 | 1.000 |
