# Effort 003: run all 100 cases on Gemini (separate from baseline artifacts)

- **State:** complete (2026-12-03)
- **Depth:** minimal
- **Depends on:** effort 001 (complete); independent of effort 002 (Groq hidden rerun remains `planning`)

## Requirements delta
- NEW `gemini` provider in `ledger/llm.py` using Google's OpenAI-compatible Gemini endpoint
  (`https://generativelanguage.googleapis.com/v1beta/openai`), `GEMINI_API_KEY` / `GEMINI_API_KEYS`, and `GEMINI_MODEL`.
- NEW `.env` stores `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash`, and `GEMINI_REASONING_EFFORT=low` separately
  without changing the default `LLM_PROVIDER=groq` / `xai` settings. `.env.example` documents the Gemini variables (no secrets).
- NEW separate 100-case output directory `results/gemini/` (`answers_public.jsonl`, `answers_hidden.jsonl`,
  `tg_query_log.jsonl`, `public_check.json`, `metrics.json`) so root submission artifacts stay untouched.
- CHANGED `scripts/check_public.py` accepts `--out` (defaults to `results/public_check.json`) and uses `make_llm()`
  for the optional judge.

## Results (live TigerGraph, `gemini-3.5-flash`)
- Public (50): **95.0%** accuracy (`results/gemini/public_check.json`), 205,698 input / 9,904 output tokens, p50 5,936 ms, p95 13,578 ms, 312.0 s total, 0 errors.
- Hidden (50): 205,392 input / 10,918 output tokens, p50 5,686 ms, p95 15,610 ms, 373.2 s total, 0 errors.
- `verify_submission.py`: 134 public + 145 hidden TigerGraph steps matched `results/gemini/tg_query_log.jsonl`, `problems: 0`.
- `python -m pytest -q`: 42 passed.
- Comparison: `gpt-oss-120b` (Efforts 001 + 002) remains the primary/best submission (`96.3%` vs `95.0%` public; archived in `docs/RESULTS_REPORT.md`).

## Stage log
| Stage | Status |
|---|---|
| planning | done |
| gemini provider + script flags | done |
| run all 100 cases into `results/gemini/` | done |
| score, metrics, verify | done |
