# Runbook: rerunning tomorrow (effort 002)

Run from the repo root in Git Bash. `data/corpus.jsonl` and `data/questions_*.jsonl` are gitignored, so they
must already be in `data/` (they are on this machine). `.env` holds the TigerGraph secret and LLM keys.

## Facts that bit us on 2026-12-02
| Problem | What happens | What to do |
|---|---|---|
| **Groq daily quota** | each of the 5 keys has 200k tokens/day for `gpt-oss-120b`, on a rolling 24 h window. One 50-question set uses ~270k tokens. On 2 Dec the keys were used until ~11:45 UTC (17:15 IST); after that the client silently hands every call to xAI grok | run after **~11:45 UTC / 17:15 IST on 3 Dec** for the full quota; do the check in step 1; no dev experiments on Groq before the run |
| **Savanna auto-suspends** | calls return an HTML loading page (or 502) instead of JSON | step 2 wakes it; it takes a few minutes |
| **Fallback hides quota trouble** | `LLM_FALLBACK_PROVIDER=xai` in `.env` switches to grok as soon as all Groq keys must wait > 20 s | for a pure gpt-oss run, start the run with `LLM_FALLBACK_PROVIDER=` (empty overrides `.env`); calls then wait for Groq instead |
| **Query log must match the answers** | `verify_submission.py` checks every TigerGraph trace step against `logs/tg_query_log.jsonl` | write the run's log to a separate file (`TG_QUERY_LOG=...`) and merge as in step 4 |
| **`check_public.py` overwrites `results/public_check.json`** | scoring a scratch run replaces the committed scores | only score the files you will commit, or back the JSON up first |

## Steps

1. **Check the Groq quota** (each key needs ~55k+ free tokens; 5 keys ≈ one set):

```bash
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PYTHONPATH=. python - <<'PY'
import httpx, ledger.config
from ledger.config import settings
from ledger.llm import _clean
for i, k in enumerate(settings.llm_keys):
    r = httpx.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {_clean(k)}"},
                   json={"model": "openai/gpt-oss-120b", "max_completion_tokens": 20, "reasoning_effort": "low",
                         "messages": [{"role": "user", "content": "Say ok."}]}, timeout=60)
    print(i, r.status_code, r.text[:200] if r.status_code != 200 else "ok")
PY
```
A `429 ... tokens per day (TPD): Limit 200000, Used N` line says how much is used. Wait if most keys are near 200000.

2. **Wake TigerGraph** (repeat until it prints `savanna ok`):

```bash
TG_QUERY_LOG=/dev/null python -c "
from ledger.graph.tg import connect, TigerGraphStore
from pathlib import Path
print('savanna ok', TigerGraphStore(connect(), Path('nul')).q_sport_list() is not None)"
```

3. **Run the hidden set on gpt-oss only**, into scratch files:

```bash
mkdir -p scratch
LLM_FALLBACK_PROVIDER= TG_QUERY_LOG=scratch/tglog_hidden.jsonl \
  python scripts/run.py data/questions_hidden.jsonl scratch/answers_hidden.jsonl --backend tigergraph
```
Expect ~8–10 min and a last line `done: 50 answers ...; system errors: none`. Confirm the model:

```bash
python -c "
import json,collections
print(collections.Counter(s.get('model') for l in open('scratch/answers_hidden.jsonl',encoding='utf-8') for s in json.loads(l)['trace'] if s.get('model')))"
```

4. **Merge the query log** (run this BEFORE replacing `answers_hidden.jsonl`: it uses the current hidden file
   to find where the old hidden run starts in the log):

```bash
python - <<'PY'
import json
first = json.loads(open("answers_hidden.jsonl", encoding="utf-8").readline())
ids = set(next(s for s in first["trace"] if s["tool"] == "catalog_cache")["request_ids"])
lines = open("logs/tg_query_log.jsonl", encoding="utf-8").read().splitlines()
cut = next(i for i, l in enumerate(lines) if json.loads(l).get("request_id") in ids)
new = open("scratch/tglog_hidden.jsonl", encoding="utf-8").read().splitlines()
open("logs/tg_query_log.jsonl", "w", encoding="utf-8", newline="\n").write("\n".join(lines[:cut] + new) + "\n")
print("kept public lines", cut, "| dropped old hidden lines", len(lines) - cut, "| new hidden lines", len(new))
PY
```

5. **Install, recompute, verify:**

```bash
cp scratch/answers_hidden.jsonl answers_hidden.jsonl
cp answers_hidden.jsonl results/answers_hidden.jsonl
python scripts/metrics.py answers_public.jsonl answers_hidden.jsonl metrics.json --public-check results/public_check.json
python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl --log logs/tg_query_log.jsonl   # problems: 0
python -m pytest -q
```

6. **README:** replace the paragraph starting "The hidden set ran with the same configuration" (section
   Results) with the new hidden numbers from `metrics.json` (`hidden.latency_ms_p95`, `hidden.total_run_time_s`) and
   say it ran on gpt-oss. Nothing else in the README changes; the GIF and chart use the public set only.

7. **Commit and push** (ask first):

```bash
git add answers_hidden.jsonl results/answers_hidden.jsonl logs/tg_query_log.jsonl metrics.json README.md aidlc-docs
git commit -m "chore(submission): hidden set rerun on gpt-oss-120b"
git push origin fix/round2-v2 && git push origin fix/round2-v2:main
```

## If you also need to rerun the public set
Same as steps 3–5 with `questions_public.jsonl`; that needs another ~270k Groq tokens (so a second fresh quota
window). Then score it: `python scripts/check_public.py data/questions_public.jsonl answers_public.jsonl`. Update
the README results table, `docs/assets/results.json` (the "v2 · gpt-oss (final)" entry), the two badges, and
rerender: `python scripts/make_readme_assets.py --answers answers_public.jsonl --qid r2-pub-041 --questions
data/questions_public.jsonl`. For the log merge, keep the hidden lines and replace the public ones instead.

## Faster alternative (no Groq needed)
`LLM_PROVIDER=xai` runs everything on grok: ~2.5 min per set, p95 ~7 s, public 95.0% twice, ~$0.15 per set.
