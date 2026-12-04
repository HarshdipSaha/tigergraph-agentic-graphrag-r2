# Live Benchmark & Submission Report (2026-12-03)

All runs below executed end-to-end against live **TigerGraph Savanna** (`LedgerR2`, 21 installed GSQL queries) with `0` missing qids and `0` system errors. The **primary submission** (`answers_public.jsonl`, `answers_hidden.jsonl`) uses `openai/gpt-oss-120b` on Groq (with xAI `grok-4.20` fallback on rate-limit saturation) because it achieved the highest public accuracy (**96.3%**).

## 1. Summary Comparison (All 100 Cases)

| Configuration | Split | LLM steps by model | Accuracy | `not_in_corpus` / `partial` | Latency p50 / p95 | Total run time | Tokens (in / out) | Files |
|---|---|---|---:|---|---:|---:|---:|---|
| **v2 Primary Submission** | Public (50) | 70 `gpt-oss-120b`, 3 `grok-4.20` | **96.3%** | 4 / 2 | 5,078 / 40,375 ms | 590.6 s | 267,283 / 12,499 | [answers_public.jsonl](../answers_public.jsonl) |
| **v2 Primary Submission** | Hidden (50) | 72 `gpt-oss-120b`, 1 `grok-4.20` | — (unlabelled) | 4 / 3 | 4,452 / 26,468 ms | 437.7 s | 259,230 / 13,263 | [answers_hidden.jsonl](../answers_hidden.jsonl) |
| v2 Gemini Run | Public (50) | 76 `gemini-3.5-flash` | 95.0% | 5 / 2 | 5,936 / 13,578 ms | 312.0 s | 205,698 / 9,904 | [results/gemini/answers_public.jsonl](../results/gemini/answers_public.jsonl) |
| v2 Gemini Run | Hidden (50) | 77 `gemini-3.5-flash` | — (unlabelled) | 8 / 3 | 5,686 / 15,610 ms | 373.2 s | 205,392 / 10,918 | [results/gemini/answers_hidden.jsonl](../results/gemini/answers_hidden.jsonl) |
| Earlier v2 xAI Hidden Run (replaced) | Hidden (50) | 74 `grok-4.20-0309-non-reasoning` | — (unlabelled) | 8 / 6 | 1,797 / 5,312 ms | 140.7 s | 270,755 avg×50 (~5,415.1/q) | replaced in Effort 002 |

- **Public citation metrics** (per-question macro average over non-empty gold/predicted sets):
  - `gpt-oss-120b` primary (`answers_public.jsonl`): macro precision `0.925`, recall `0.986` (`0.928 / 0.987` in [README.md](../README.md)); micro precision `0.949`, recall `0.989`.
  - `gemini-3.5-flash` (`results/gemini/answers_public.jsonl`): macro precision `0.885`, recall `0.944`; micro precision `0.917`, recall `0.888`.
- **Submission artifacts** ([metrics.json](../metrics.json), [logs/tg_query_log.jsonl](../logs/tg_query_log.jsonl)):
  - Every TigerGraph step matches the query log (`125` public + `124` hidden steps for primary submission; `134` public + `145` hidden steps for Gemini under [results/gemini/tg_query_log.jsonl](../results/gemini/tg_query_log.jsonl)).

## 2. Public Set Per-Question Differences (`gpt-oss-120b` vs `gemini-3.5-flash`)

Out of 50 public questions ([results/public_check.json](../results/public_check.json) vs [results/gemini/public_check.json](../results/gemini/public_check.json)), 46 scored identically (45 at `1.0`, plus `r2-pub-048` at `0.0` on both):

| QID | `gpt-oss-120b` | `gemini-3.5-flash` | Notes |
|---|---:|---:|---|
| `r2-pub-020` | 0.50 | **1.00** | Gemini included full disqualification + medal outcome details |
| `r2-pub-045` | 0.67 | **1.00** | Gemini matched 3/3 facts vs 2/3 |
| `r2-pub-024` | **1.00** | 0.50 | Gemini covered 2 of the key facts, missed part |
| `r2-pub-034` | **1.00** | 0.00 | Gemini returned `not_in_corpus` instead of `answered` (9/9 facts) |
| `r2-pub-048` | 0.00 | 0.00 | Both missed `0/2` facts |

## 3. Hidden Set Comparison (xAI Fallback vs Gemini vs Final `gpt-oss-120b`)

Hidden labels are not published, so accuracy is not claimed. Comparing status changes on known issues noted in [Effort 001](../aidlc-docs/efforts/001-v2-verifier/effort-state.md):

| QID | Old xAI fallback | Gemini (`gemini-3.5-flash`) | Final `gpt-oss-120b` |
|---|---|---|---|
| `r2-008` | `answered` | `not_in_corpus` | **`answered`** (Kjellberg 2028 golds) |
| `r2-013` | `partial` | `answered` | **`answered`** |
| `r2-015` | `answered` | `partial` | `partial` (total years not established in provided evidence) |
| `r2-017` | `not_in_corpus` | `answered` | **`answered`** (`Yes; she won again in 2026.`) |
| `r2-020` | `partial` | `answered` | **`answered`** (includes nationality transfer explanation) |
| `r2-021` | `not_in_corpus` | `not_in_corpus` | **`answered`** (9,000 m split cannot be certified) |

## 4. Verification Results

- `python -m pytest -q`: **42 passed** (offline unit tests, incl. Gemini `send_seed` omission and truncated-JSON retry tests).
- `python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl --log logs/tg_query_log.jsonl --metrics metrics.json`: **125** public + **124** hidden TigerGraph steps checked, **`problems: 0`**.
- `python scripts/verify_submission.py results/gemini/answers_public.jsonl results/gemini/answers_hidden.jsonl --log results/gemini/tg_query_log.jsonl --metrics results/gemini/metrics.json`: **134** public + **145** hidden TigerGraph steps checked, **`problems: 0`**.

## 5. 3-Pipeline Public Comparison (2026-12-04, `openai/gpt-oss-120b` on Live TigerGraph Savanna `v4.2.6`)

| Pipeline | Retrieval / Reasoning | Accuracy | Tokens / query (avg) | Latency avg (p50 / p95) | Whole set | Files |
|---|---|---:|---:|---:|---:|---|
| RAG (`scripts/run_baselines.py rag`) | `chunk_search` (`k=6`) + 1 LLM call | 33.9% | 1,202.0 | 1.23 s (1,125 / 2,202 ms) | 61.5 s | [rag_public.jsonl](../results/baselines/rag_public.jsonl), [rag_metrics.json](../results/baselines/rag_metrics.json) |
| GraphRAG (`scripts/run_baselines.py graphrag`) | `chunk_search` (`k=5`) + 1-hop `events_by_doc` & `claims_for` + 1 LLM call | 39.3% | 1,664.7 | 2.32 s (1,765 / 4,687 ms) | 116.0 s | [graphrag_public.jsonl](../results/baselines/graphrag_public.jsonl), [graphrag_metrics.json](../results/baselines/graphrag_metrics.json) |
| **Agentic GraphRAG** (Primary Submission) | Planner + 21 GSQL queries + resolver + compose + verifier | **96.3%** | 5,595.6 | 11.81 s (5,078 / 40,375 ms) | 590.6 s | [answers_public.jsonl](../answers_public.jsonl), [metrics.json](../metrics.json) |
