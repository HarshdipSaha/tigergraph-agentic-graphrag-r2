# Live Benchmark & Submission Report (2026-12-04)

All runs below executed end-to-end against live **TigerGraph Savanna** (`LedgerR2`, `v4.2.6`, 21 installed GSQL queries) with `0` missing qids, `0` system errors, and **100% single-LLM isolation** (no fallback mixing). The **primary submission** (`answers_public.jsonl`, `answers_hidden.jsonl`) runs purely on **`openai/gpt-oss-120b`** (`71/71` public steps, `73/73` hidden steps) because it achieved the highest public accuracy (**97.3%**).

## 1. Agentic GraphRAG Summary (100 Cases per Provider)

| Configuration | Split | LLM steps (100% pure) | Accuracy | `not_in_corpus` / `partial` | Latency avg (p50 / p95) | Total run time | Tokens (in / out) | Files |
|---|---|---|---:|---|---:|---:|---:|---|
| **v2 Primary Submission** | Public (50) | 71 `openai/gpt-oss-120b` | **97.3%** | 4 / 2 | 8.47 s (3,844 / 25,858 ms) | 423.6 s | 260,307 / 12,378 | [answers_public.jsonl](../answers_public.jsonl) |
| **v2 Primary Submission** | Hidden (50) | 73 `openai/gpt-oss-120b` | — (unlabelled) | 5 / 3 | 8.27 s (3,562 / 29,733 ms) | 413.2 s | 259,148 / 13,553 | [answers_hidden.jsonl](../answers_hidden.jsonl) |
| v2 Gemini Suite | Public (50) | 76 `gemini-3.5-flash` | 95.0% | 5 / 2 | 6.24 s (5,936 / 13,578 ms) | 312.0 s | 205,698 / 9,904 | [results/gemini/answers_public.jsonl](../results/gemini/answers_public.jsonl) |
| v2 Gemini Suite | Hidden (50) | 77 `gemini-3.5-flash` | — (unlabelled) | 8 / 3 | 7.46 s (5,686 / 15,610 ms) | 373.2 s | 205,392 / 10,918 | [results/gemini/answers_hidden.jsonl](../results/gemini/answers_hidden.jsonl) |

- **Public citation metrics** (per-question macro average over non-empty gold/predicted sets):
  - `openai/gpt-oss-120b` pure (`answers_public.jsonl`): macro precision `0.922`, recall `0.972`.
  - `gemini-3.5-flash` (`results/gemini/answers_public.jsonl`): macro precision `0.885`, recall `0.944`.
- **Submission artifacts** ([metrics.json](../metrics.json), [logs/tg_query_log.jsonl](../logs/tg_query_log.jsonl)):
  - Every TigerGraph step matches the query log (`123` public + `124` hidden steps for primary submission; `134` public + `145` hidden steps for Gemini under [results/gemini/tg_query_log.jsonl](../results/gemini/tg_query_log.jsonl)).

## 2. Independent 3-Pipeline Comparisons (Public 50, Live Savanna `v4.2.6`)

### `openai/gpt-oss-120b` (100% single-LLM, 50/50)

| Pipeline | Retrieval / Reasoning | Accuracy | Tokens / query (avg) | Latency avg (p50 / p95) | Whole set | Files |
|---|---|---:|---:|---:|---:|---|
| RAG (`scripts/run_baselines.py rag`) | `chunk_search` (`k=6`) + 1 LLM call | 33.9% | 1,202.0 | 1.23 s (1,125 / 2,202 ms) | 61.5 s | [rag_public.jsonl](../results/baselines/rag_public.jsonl), [rag_metrics.json](../results/baselines/rag_metrics.json) |
| GraphRAG (`scripts/run_baselines.py graphrag`) | `chunk_search` (`k=5`) + 1-hop `events_by_doc` & `claims_for` + 1 LLM call | 39.3% | 1,664.7 | 2.32 s (1,765 / 4,687 ms) | 116.0 s | [graphrag_public.jsonl](../results/baselines/graphrag_public.jsonl), [graphrag_metrics.json](../results/baselines/graphrag_metrics.json) |
| **Agentic GraphRAG** (Primary Submission) | Planner + 21 GSQL queries + resolver + compose + verifier | **97.3%** | 5,453.7 | 8.47 s (3,844 / 25,858 ms) | 423.6 s | [answers_public.jsonl](../answers_public.jsonl), [metrics.json](../metrics.json) |

### `gemini-3.5-flash` (100% single-LLM, 50/50)

| Pipeline | Retrieval / Reasoning | Accuracy | Tokens / query (avg) | Latency avg (p50 / p95) | Whole set | Files |
|---|---|---:|---:|---:|---:|---|
| RAG (`scripts/run_baselines.py rag`) | `chunk_search` (`k=6`) + 1 LLM call | 32.4% | 1,149.9 | 2.03 s (1,859 / 3,328 ms) | 101.6 s | [rag_public.jsonl](../results/gemini/rag_public.jsonl), [rag_metrics.json](../results/gemini/rag_metrics.json) |
| GraphRAG (`scripts/run_baselines.py graphrag`) | `chunk_search` (`k=5`) + 1-hop `events_by_doc` & `claims_for` + 1 LLM call | 41.6% | 1,695.5 | 2.87 s (2,625 / 5,062 ms) | 143.6 s | [graphrag_public.jsonl](../results/gemini/graphrag_public.jsonl), [graphrag_metrics.json](../results/gemini/graphrag_metrics.json) |
| **Agentic GraphRAG** (Gemini Archive) | Planner + 21 GSQL queries + resolver + compose + verifier | **95.0%** | 4,312.0 | 6.24 s (5,936 / 13,578 ms) | 312.0 s | [answers_public.jsonl](../results/gemini/answers_public.jsonl), [metrics.json](../results/gemini/metrics.json) |

## 3. Verification Results

- `LEDGER_BACKEND=memory python -m pytest -q`: **42 passed** (offline unit tests, incl. Gemini `send_seed` omission and truncated-JSON retry tests).
- `python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl --log logs/tg_query_log.jsonl --metrics metrics.json`: **123** public + **124** hidden TigerGraph steps checked, **`problems: 0`**.
- `python scripts/verify_submission.py results/gemini/answers_public.jsonl results/gemini/answers_hidden.jsonl --log results/gemini/tg_query_log.jsonl --metrics results/gemini/metrics.json`: **134** public + **145** hidden TigerGraph steps checked, **`problems: 0`**.
