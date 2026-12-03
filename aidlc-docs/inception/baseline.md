# Baseline (brownfield, depth: minimal)

Reverse-engineered from the code on 2026-12-02 (commit `5fc7dd6`). The detailed design lives in `README.md` and
`docs/ARCHITECTURE.md`; this file only fixes the baseline that efforts are measured against.

## Requirements (from the hackathon brief, Round 2)
- R1 Answer unseen questions over the 3,530-document corpus with TigerGraph at answer time.
- R2 Each answer: `qid, status (answered|partial|not_in_corpus), answer, explanation, citations, input_tokens,
  output_tokens, latency_ms, trace`; TigerGraph trace steps must match `logs/tg_query_log.jsonl`.
- R3 Say `not_in_corpus` / `partial` instead of guessing; official beats provisional / superseded / unverified.
- R4 Deliverables: `answers_public.jsonl`, `answers_hidden.jsonl`, `metrics.json`, query log, one-command
  `./build.sh` and `./run.sh`.
- R5 Project rule: no question-specific regexes, IDs or answers in code; tests use invented names.

## Architecture
plan (1 strict-JSON LLM call) → ground slots (TigerGraph catalogs) → 21 installed GSQL queries → resolver (code)
→ render rows or compose (1 LLM call) → verifier (code) → one repair round.

## Components
| Component | Path |
|---|---|
| parsers, claims | `ledger/parse/`, `ledger/claims.py` |
| graph (schema, queries, TigerGraph + memory stores) | `ledger/graph/` |
| agent (planner, tools, resolver, compose, verify, pipeline) | `ledger/agent/` |
| LLM client (Groq keys → xAI fallback) | `ledger/llm.py` |
| scripts (build, run, check, metrics, verify, README assets) | `scripts/` |

## Stack
Python 3.12 · TigerGraph Savanna 4.2.6 (graph `LedgerR2`) · Groq `openai/gpt-oss-120b` · xAI
`grok-4.20-0309-non-reasoning` · local `all-MiniLM-L6-v2` embeddings · pytest (40 offline tests).
