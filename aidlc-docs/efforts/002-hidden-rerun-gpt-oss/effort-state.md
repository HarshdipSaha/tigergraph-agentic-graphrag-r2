# Effort 002: rerun the hidden set on gpt-oss

- **State:** complete (2026-12-03)
- **Depth:** minimal
- **Depends on:** effort 001 (complete)
- **Runbook:** [runbook.md](runbook.md)

## Requirements delta
- CHANGED `answers_hidden.jsonl` (and `results/answers_hidden.jsonl`) must come from the default model
  (`openai/gpt-oss-120b`), like the public answers, not from the xAI fallback.
- CHANGED `logs/tg_query_log.jsonl`, `metrics.json`, README hidden note regenerated to match.
- Unchanged: code, public answers (unless you choose to rerun both; see runbook step 0).

## Acceptance
- every LLM step in `answers_hidden.jsonl` has `"model": "openai/gpt-oss-120b"` (or only a few fallback steps) -> 72 `openai/gpt-oss-120b`, 1 `grok-4.20-0309-non-reasoning` (`r2-046` plan)
- `run.py` ends with `system errors: none` -> done (50 answers in 438s, `system errors: none`)
- `verify_submission.py ... --log logs/tg_query_log.jsonl` prints `problems: 0` -> done (125 public + 124 hidden TG steps, `problems: 0`)
- `python -m pytest` passes -> done (42 passed)

## Stage log
| Stage | Status |
|---|---|
| planning | done (this file + runbook) |
| run hidden on gpt-oss | done (72 gpt-oss + 1 xAI fallback, 437.7 s, p95 26.5 s) |
| regenerate log / metrics / README note | done |
| commit + push (needs your OK) | done |
