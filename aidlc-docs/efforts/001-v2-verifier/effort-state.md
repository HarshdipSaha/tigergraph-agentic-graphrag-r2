# Effort 001: v2 verifier architecture

- **State:** complete (2026-12-02)
- **Depth:** minimal
- **Commit:** `5fc7dd6` on `fix/round2-v2`, fast-forwarded to `main` and pushed. Tag `round2-submission` still
  marks the old submission (`84985b8`).

## Requirements delta (vs baseline before v2)
- NEW verifier (`ledger/agent/verify.py`): year scope, grounding of names/numbers, confirmed-value status,
  row-linked citations; one repair round.
- NEW hybrid text fallback (literal + vector, RRF) when a named subject has no structured record.
- NEW LLM provider chain Groq → xAI; errored questions retried at run end; catalogs read once per run.
- CHANGED README (demo GIF, results chart via `scripts/make_readme_assets.py`).

## Results (live TigerGraph, public set, `scripts/check_public.py`)
| Run | Accuracy | Cite P / R | p95 | Errors |
|---|---:|---:|---:|---:|
| Submitted (old) | 94.3% | 0.969 / 0.886 | 23.0 s | 0 |
| v2 final (in repo) | 96.3% | 0.928 / 0.987 | 40.4 s | 0 |

`verify_submission.py`: 0 problems. 40 tests pass.

## Known gaps (carried to effort 002)
- The hidden set in the repo was answered by **xAI grok**, not gpt-oss: the Groq keys hit their 200k
  tokens-per-day limit during the public run. Against the old submission, grok's hidden answers regressed on
  r2-017 (plan pinned year=2014), r2-020 (dropped the "why"), r2-021 ("what can be reported" marked
  not_in_corpus); improved r2-015 and r2-013.
- p95 latency (40.4 s) is set by Groq rate-limit waits, not TigerGraph.
- `docs/ARCHITECTURE_IMPROVEMENTS.md` is deliberately not committed (names other teams).
