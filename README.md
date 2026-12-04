<div align="center">

# 🧾 Evidence-Ledger GraphRAG

### Your RAG pipeline answers a blog and a signed jury verdict the same way. This one knows which document wins, and proves it.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![TigerGraph](https://img.shields.io/badge/TigerGraph-Savanna%20%2B%2021%20GSQL%20queries-f7941e?style=flat-square)](ledger/graph/queries.gsql)
[![Accuracy](https://img.shields.io/badge/public%20accuracy-96.3%25-3fb950?style=flat-square)](results/public_check.json)
[![Citations](https://img.shields.io/badge/citation%20recall-0.987-3fb950?style=flat-square)](metrics.json)
[![Errors](https://img.shields.io/badge/system%20errors-0-3fb950?style=flat-square)](answers_public.jsonl)
[![Tests](https://img.shields.io/badge/tests-42%20offline-3fb950?style=flat-square)](tests/)
[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://evidence-ledger-r2.streamlit.app/)
[![Hackathon](https://img.shields.io/badge/TigerGraph-Agentic%20GraphRAG%20Hackathon%20R2-0d1117?style=flat-square)](#)

**[Live Demo](https://evidence-ledger-r2.streamlit.app/)** · **[How it works](#how-it-works)** · **[Architecture](#architecture)** · **[Results](#results)** · **[What changed in v2](#what-changed-in-v2-the-verifier)** · **[A trace](#one-answer-end-to-end)** · **[Try it](#try-it)**

</div>

<div align="center">
  <img src="docs/assets/demo.gif" alt="One public question answered live: the planner picks the source_claims tool, four installed GSQL queries run on TigerGraph, the resolver ranks 16 claims by authority tier, the compose call writes the answer, and the verifier checks grounding and links one more citation. The last frame compares the submitted run with the new architecture." width="900">
</div>

---

## The question a similarity search can't settle

> *A blog published on July 24 lists Bouchardy third. Does that supersede the athletics jury's result? Explain.*

The corpus holds 16 claims about that race: a provisional screen, a blog, a newsletter, timing exports, and a signed
photo-finish jury decision. Vector search returns whichever of them *sound* most like the question, and the blog
sounds exactly like it. A model reading the top-k chunks has no way to know that the blog is a fan post repeating a
screen that was later overturned.

The graph does know. Every source record carries an **authority tier** taken from its document type, a publication
time, the claims it asserts, and `SUPERSEDES` / `DERIVED_FROM` edges to the records it replaces or copies. So the
answer is computed, not guessed: the tier-5 blog loses to the tier-1 jury decision, which has been in force since
23 July 22:15 PDT. The model only writes the sentence, and code checks that sentence before it ships.

## How it works

The LLM plans; TigerGraph does every lookup, count and ranking; code decides what is official; the LLM writes prose
only over evidence the graph pinned; and a code verifier gets one chance to send the answer back.

| Stage | Who does it | What it guarantees |
|---|---|---|
| **Plan** | 1 strict-JSON LLM call over 11 tools | the model chooses tools and slots, it never writes GSQL |
| **Ground** | TigerGraph catalog queries | every sport, event, athlete and Games in the plan exists in the graph (one replan if not) |
| **Execute** | 21 installed GSQL queries with accumulators | counts, lists and rankings come from the engine; the certificate records the scanned bound |
| **Resolve** | code, no LLM | authority tier beats recency, superseded claims drop, copies collapse, an official "unknown" stays unknown |
| **Render / compose** | rows rendered verbatim, or 1 LLM call over pinned evidence | citations must be pinned documents; verdicts can't be upgraded |
| **Verify** | code, no LLM | year scope, grounded names and numbers, confirmed-value status, row-linked citations; one repair round |

## Architecture

```mermaid
flowchart TD
    Q[question] --> P["plan: 1 LLM call, strict JSON schema over 11 tools"]
    P --> G["ground slots against cached graph catalogs"]
    G -->|several candidates| D["disambiguate: small LLM call, candidates only"]
    G -->|no match| RP["one replan with the graph's observation"]
    RP --> G
    D --> X
    G -->|unique| X["installed GSQL queries with accumulators"]
    X --> R["resolver (no LLM): coverage, bounds, authority tiers, as-of time"]
    X -->|named subject not found| H["hybrid text search: literal hits + chunk vectors, RRF"]
    H --> C
    R -->|structured rows| A["render from rows (no LLM)"]
    R -->|prose or conflicting sources| C["compose: 1 LLM call over pinned evidence only"]
    C --> V{"verifier (code)"}
    A --> O
    V -->|"scope / grounding failed"| FIX["one repair: re-run tool with the right years, or re-compose with the checker's note"]
    FIX --> O
    V -->|pass| O["answer + status + row-linked citations + trace + certificate"]

    subgraph TigerGraph Savanna
        GR[("Event · Games · Athlete · Film · OfficeTerm · SourceRecord · Claim")]
        CH[("Chunk vectors (384-d)")]
    end
    X --> GR
    H --> CH
```

The LLM sits behind a provider chain: `openai/gpt-oss-120b` on Groq first, and xAI `grok-4.20` (same strict JSON
schema) if every Groq key is rate-limited or out of quota (`LLM_PROVIDER=gemini` is also supported for `gemini-3.5-flash`).
A question that still errors is retried at the end of the run instead of being saved as "not in corpus".

## Results

<div align="center">
  <img src="docs/assets/baselines.png" alt="Three bar charts comparing RAG (33.9%), GraphRAG (39.3%), and Evidence-Ledger Agentic GraphRAG (96.3%) on the 50 public questions with openai/gpt-oss-120b on live TigerGraph Savanna." width="900">
</div>

### 3-Pipeline Comparison (Same 50 Public Questions, Same LLM, Same Scorer)

| Pipeline | Retrieval / Reasoning | Accuracy | Tokens / query (avg) | Latency (avg) | Whole set | System errors |
|---|---|---:|---:|---:|---:|---:|
| **RAG** ([`rag_public.jsonl`](results/baselines/rag_public.jsonl)) | `chunk_search` (`k=6`) + 1 LLM call | 33.9% | 1,202.0 | 1.23 s | 61.5 s | 0 |
| **GraphRAG** ([`graphrag_public.jsonl`](results/baselines/graphrag_public.jsonl)) | `chunk_search` (`k=5`) + 1-hop `events_by_doc` & `claims_for` + 1 LLM call | 39.3% | 1,664.7 | 2.32 s | 116.0 s | 0 |
| **Agentic GraphRAG** ([`answers_public.jsonl`](answers_public.jsonl)) | LLM planner → 21 installed GSQL queries → deterministic resolver → compose → verifier | **96.3%** | 5,595.6 | 11.81 s | 590.6 s | 0 |

- **Why RAG (33.9%) and GraphRAG (39.3%) collapse on Round 2 (+57 pp gap):** top-k vector chunks cannot produce exhaustive lists or multi-edition counts, and 1-hop graph neighbors without authority-tier resolution or supersession rules still trust blogs and provisional drafts over signed jury decisions.
- **Why Agentic GraphRAG hits 96.3%:** TigerGraph accumulators compute counts, rankings, and series bounds in-engine (~`0.94 s` total TigerGraph time per question), the resolver enforces authority tiers and `as_of` precedence in code, and the verifier catches scope and grounding slips before shipping. (The `11.81 s` average latency reflects Groq free-tier TPM cooldowns; `p50` is `5.08 s`, and the same pipeline runs in `6.24 s` avg on Gemini `3.5-flash` or `2.9 s` avg on xAI `grok-4.20`.)

### Architecture Evolution (v1 Submission → v2 Verifier & Cross-Provider Runs)

<div align="center">
  <img src="docs/assets/results.png" alt="Three bar charts comparing the submitted run with the new architecture on the 50 public questions: accuracy, citation recall and p95 latency." width="900">
</div>

Same 50 public questions, same live TigerGraph graph, same scorer (`scripts/check_public.py`, fact-level, with a
Groq judge for free-text answers):

| Run | LLM | Accuracy | Citation precision / recall | p95 latency | Whole set | System errors |
|---|---|---:|---:|---:|---:|---:|
| Round 2 submission (tag `round2-submission`) | gpt-oss-120b | 94.3% | 0.969 / 0.886 | 23.0 s | 384 s | 0 |
| **v2, final run (answer files in this repo)** | gpt-oss-120b, xAI fallback | **96.3%** | 0.928 / **0.987** | 40.4 s | 591 s | 0 |
| v2, earlier run | gpt-oss-120b, xAI fallback | 97.3% | 0.930 / 0.973 | 29.7 s | 436 s | 0 |
| v2, earlier run | gpt-oss-120b, xAI fallback | 95.3% | 0.930 / 0.973 | 28.5 s | 451 s | 0 |
| v2 | xAI grok-4.20 | 95.0% | 0.897 / 0.995 | 6.8 s | 145 s | 0 |
| v2 | xAI grok-4.20 | 95.0% | 0.902 / 1.000 | 6.7 s | 146 s | 0 |

- **Citation recall went from 0.886 to 0.987.** The verifier adds every source record whose value the answer
  states, plus the records those copy, so a "which document is right" answer cites the losing documents too.
- **xAI grok is the fast option.** The same pipeline with grok as the primary model answered the set in about
  2.5 minutes at 95.0% (p95 6.7 s, citation recall 1.000). gpt-oss stays the default because it is more accurate;
  its p95 is set by Groq's per-key rate limits, not by TigerGraph (graph calls are ~250 ms each).

`metrics.json` is computed by `scripts/metrics.py` from the two answer files only. `results/public_check.json` holds the
per-question scores. `python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl` checks every
field, token sum and timing, and that every TigerGraph trace step matches a line in `logs/tg_query_log.jsonl`.
Hidden labels aren't published, so no hidden accuracy is claimed. The hidden set ran with the same `gpt-oss-120b` +
xAI fallback configuration (72/73 LLM steps on `openai/gpt-oss-120b`, 1 fallback step on `r2-046`): hidden p95
26.5 s, 437.7 s for the whole set, 0 system errors.

A separate 100-case benchmark run on **Gemini (`gemini-3.5-flash`)** is also archived under `results/gemini/`
(public 95.0%, p95 13.6 s, 312.0 s total; hidden p95 15.6 s, 373.2 s total; 0 errors); `gpt-oss-120b` remains the
primary submission for its higher public accuracy (96.3%). See [`docs/RESULTS_REPORT.md`](docs/RESULTS_REPORT.md) for the
full cross-provider comparison.

## What changed in v2: the verifier

Round 2's misses were rarely a wrong lookup. They were answers that said a little too much or cited too little: a
range of years wider than the question asked, a confirmed value stated when only a blog had it, a correct answer
that didn't cite the documents it argued against. v2 adds a code verifier between compose and output
([`ledger/agent/verify.py`](ledger/agent/verify.py)), plus three retrieval fixes.

| Change | What it does |
|---|---|
| **Scope check** | if the rows cover editions outside the years the question names, re-run the tool with that year range |
| **Grounding check** | multi-word names and numbers in the answer that appear nowhere in the evidence trigger one re-compose, with the offending items as the checker's note |
| **Confirmed-value check** | a question asking what is "confirmed" or "official" can't be `answered` unless the resolver found an official record for the claim family the answer talks about |
| **Row-linked citations** | every record whose value the answer states, the event article when its value is used, and the sources a cited copy repeats |
| **Hybrid text fallback** | when a named athlete, person or film has no structured record, search literal hits and chunk vectors in TigerGraph (reciprocal rank fusion) before abstaining |
| **Wider claim search** | a source-record lookup that starts from a person pulls in every rival claim about the same event; numbers quoted in the question help rank records |
| **Run-level reliability** | sport and Games catalogs read once per run; Groq → xAI fallback; errored questions retried at the end |

Every check is logged as a `verify` step in the trace, with what it found and what it changed. All of it is general:
no question IDs, names or answers appear in code, and the tests use invented data.

## One answer, end to end

The trace for the question in the GIF (from `answers_public.jsonl`, trimmed):

```json
{
 "qid": "r2-pub-041",
 "status": "answered",
 "answer": "No; the spectator blog (tier 5) does not supersede the athletics photo‑finish jury’s signed result (tier 1 official record) (official record: LA28 athletics photo‑finish jury (signed result), published 2028‑07‑23 22:15 UTC‑07:00).",
 "citations": [
  "SYN-LA28-S031",
  "SYN-LA28-S016",
  "SYN-LA28-S011"
 ],
 "input_tokens": 7705,
 "output_tokens": 442,
 "latency_ms": 5422,
 "trace": [
  {"step": 2, "tool": "plan", "tigergraph": false, "ms": 1000, "model": "openai/gpt-oss-120b", "input_tokens": 3970, "output_tokens": 160},
  {"step": 3, "tool": "source_records", "tigergraph": true, "query": "source_records", "rows": 39, "ms": 282, "request_id": "3ef92de0363448ca"},
  {"step": 4, "tool": "claims_for", "tigergraph": true, "query": "claims_for", "rows": 16, "ms": 265, "request_id": "8270272990aa4eab"},
  {"step": 5, "tool": "events_by_doc", "tigergraph": true, "query": "events_by_doc", "rows": 1, "ms": 281, "request_id": "1f2856f853e845e4"},
  {"step": 6, "tool": "doc_chunks", "tigergraph": true, "query": "doc_chunks", "rows": 2, "ms": 265, "request_id": "c38ed933579949ba"},
  {
   "step": 7,
   "tool": "tool:source_claims",
   "tigergraph": false,
   "ms": 1564,
   "args": {
    "sport": "Athletics",
    "year": 2028,
    "topic": "third place",
    "demand": "official"
   },
   "status": "ok"
  },
  {"step": 8, "tool": "compose", "tigergraph": false, "ms": 1750, "model": "openai/gpt-oss-120b", "input_tokens": 3735, "output_tokens": 282},
  {"step": 9, "tool": "verify", "tigergraph": false, "ms": 0, "check": "grounding", "result": "pass"},
  {"step": 10, "tool": "verify", "tigergraph": false, "ms": 0, "check": "citations", "result": "linked", "added": [ "SYN-LA28-S011" ]},
  {"step": 11, "tool": "status_check", "tigergraph": false, "ms": 0, "status": "answered"}
 ],
 "certificate": {
  "structural_bound": 16,
  "evidence_set_size": 16,
  "completeness_check": "pass",
  "tools": [
   "source_claims"
  ],
  "status": "answered"
 }
}
```

Every `tigergraph: true` step carries the `request_id` of its line in `logs/tg_query_log.jsonl`. LLM steps carry
their own token counts, and the answer's totals are their sums. The certificate's `structural_bound` came from the
graph and `evidence_set_size` is what the agent actually read; when they match, nothing was skipped.

## How documents become graph data (`./build.sh`)

| Corpus content | Parser | Graph data |
|---|---|---|
| 2,750 Olympic event pages (incl. 48 tournament infoboxes, 2024 / 2026 / fictional 2028) | `ledger/parse/olympic.py` | `Event` with nations/competitors/venue/date, `MEDAL` edges for every slot, team members split from glued strings, `RESULT` edges (with DSQ rows), `PART_OF` Games, `IN_SPORT`, `OF_SERIES`, `NEXT_EDITION`/`PREV_EDITION` |
| 549 film pages | `ledger/parse/film.py` | `Film` with director(s), year, budget and gross parsed to amount and currency, `DIRECTED_BY` Person |
| 73 officeholders | `ledger/parse/office.py` | one `OfficeTerm` per numbered infobox block (office, dates, length, predecessor, successor), `HELD` |
| filmography lists in person pages | `ledger/parse/mentions.py` | `Work` + `MENTIONS{section}` edges: facts that exist only inside another article |
| 39 LA 2028 source records | `ledger/parse/source.py`, `ledger/claims.py` | `SourceRecord` (authority tier from the `Source:` document type, UTC publication time) `-ASSERTS->` typed `Claim`s `-ABOUT->` `Event`, plus `SUPERSEDES` and `DERIVED_FROM` edges |
| all prose | `ledger/parse/chunk.py` | `Chunk` (section-aware) with a 384-d vector attribute, `HAS_CHUNK` |

Claims are extracted once at build time by the LLM (strict schema, temperature 0) and cached in
`data/cache/claims_raw.jsonl`, keyed by record hash, so a rebuild costs nothing and gives identical results. Authority,
times, event links and supersession are computed by code:

- **Authority** comes from the document type on the `Source:` line, not from content or recency. Tier 1: signed, certified or binding decisions, juries, signed logs. Tier 2: official records (schedules, registrations, timing exports, operations records). Tier 3: provisional boards and drafts. Tier 4: third-party or automated copies. Tier 5: blogs, fans, newsletters, headlines, witnesses, models.
- **`DERIVED_FROM`** marks a weaker document repeating an earlier value; a copy is not a second witness. **`SUPERSEDES`** marks a stronger official record replacing a value.

## The agent's tools (each is a set of installed GSQL queries; the model never writes GSQL)

| Tool | Installed queries | What the engine does |
|---|---|---|
| `event_results` | `series_catalog`, `series_events` | one event across editions; requested years vs editions in the corpus; max/min edition |
| `sport_events` | `games_events` | all events of a sport at a Games, optionally the ones a nation medalled in |
| `extreme_event` | `extreme_event` | `HeapAccum` ranking by nations/competitors; counts events with and without the value |
| `medal_table` | `medal_tally` | `MapAccum<STRING, SetAccum<STRING>>` medals by nation and by athlete (team events count once per nation) |
| `repeat_winners` | `repeat_winners` | `MapAccum<athlete‖event, SetAccum<INT>>` years per athlete-event |
| `athlete_medals` | `find_athletes`, `athlete_medals` | every `MEDAL` edge of the athlete, all colours |
| `films` | `films_by_director`, `films_by_title`, `find_mentions`, `find_text` | films with articles; ratio only when budget and gross share a currency |
| `office_terms` | `office_terms` | terms with lengths; follows predecessors/successors in the same office |
| `mentions` | `find_mentions`, `find_text` | where a subject without an article is mentioned |
| `read_text` | `doc_chunks`, `find_text`, `chunk_search` | passages from the grounded document; hybrid literal + vector search when nothing is grounded |
| `source_claims` | `claims_for`, `source_records`, `events_by_doc`, `series_events`, `doc_chunks` | every claim about an LA 2028 event/person + the event article, resolved by authority and time |

## Honesty rules (what the system will not do)

- Count, rank or list with the model. The accumulators do it, and the certificate records the scanned bound.
- Fill a missing edition, a missing `nations` value or an absent event. Missing years become `partial`; absent subjects become `not_in_corpus` with no citations.
- Promote a projection, estimate, witness note, provisional board or opened inquiry to an official value.
- Let a later publication override an earlier official decision because it is newer.
- Treat a missing log entry as proof that something did not happen.
- Ship a name or number that isn't in the evidence without one repair attempt, logged in the trace.

## Try it

```bash
pip install -r requirements.txt && pip install -e .
LEDGER_BACKEND=memory python -m pytest      # 42 tests, in-memory store, no TigerGraph or LLM needed
```

Against a live graph:

1. In TigerGraph Savanna, create a workspace (we use TigerGraph 4.2.6), then **Database Secrets → Create Secret**. A
   Savanna database secret has full GSQL rights, so no database username or password is needed.
2. Copy `.env.example` to `.env` and fill in `TG_HOST`, `TG_SECRET` and `GROQ_API_KEYS` (one key or several,
   comma-separated). Optional: `XAI_API_KEY` plus `LLM_FALLBACK_PROVIDER=xai` for the fallback,
   `LLM_PROVIDER=xai` to run on grok, or `GEMINI_API_KEY` with `LLM_PROVIDER=gemini` to run on Gemini.
3. Build and run:

```bash
./build.sh data/corpus.jsonl                                    # schema, load, 21 installed queries
./run.sh data/questions_public.jsonl answers_public.jsonl
./run.sh data/questions_hidden.jsonl answers_hidden.jsonl

python scripts/run_baselines.py rag data/questions_public.jsonl results/baselines/rag_public.jsonl
python scripts/run_baselines.py graphrag data/questions_public.jsonl results/baselines/graphrag_public.jsonl
python scripts/check_public.py data/questions_public.jsonl answers_public.jsonl
python scripts/metrics.py answers_public.jsonl answers_hidden.jsonl metrics.json
python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl
python scripts/make_readme_assets.py --answers answers_public.jsonl --qid r2-pub-041 \
    --questions data/questions_public.jsonl                     # regenerates the GIF and charts
```

**Live interactive explorer:** [https://evidence-ledger-r2.streamlit.app/](https://evidence-ledger-r2.streamlit.app/) (deployed from [`deploy/streamlit`](../../tree/deploy/streamlit)).

The first build takes about 5 minutes to load and 6 minutes to install the queries; chunk embeddings are reused
while the corpus is unchanged. Savanna workspaces auto-suspend when idle; the first call after a pause wakes them.

## Outputs

- `answers_*.jsonl`: `qid, status, answer, explanation, citations, input_tokens, output_tokens, latency_ms, trace, certificate`.
- `logs/tg_query_log.jsonl`: one line per TigerGraph call in the runs that produced the answer files (UTC timestamp, request id, query, params, rows, ms, outcome).
- `metrics.json`, `results/public_check.json`, `results/graph_counts.json`.

## Repository map

```
ledger/parse/      corpus parsers (pure functions, unit-tested)
ledger/claims.py   claim extraction (cached), graph linking, DERIVED_FROM / SUPERSEDES
ledger/graph/      schema.gsql, queries.gsql, loader, TigerGraph store (+ query log), in-memory store
ledger/agent/      planner, tools, resolver, renderer, compose, verify, pipeline
ledger/llm.py      strict-JSON client: Groq key rotation, xAI fallback, Gemini support, per-call cost
scripts/           build_graph.py, run.py, check_public.py, metrics.py, verify_submission.py, make_readme_assets.py
docs/              ARCHITECTURE.md, RESULTS_REPORT.md, assets/ (GIF, chart, results.json)
results/gemini/    separate 100-case Gemini 3.5 Flash benchmark (answers, query log, metrics)
```

<div align="center">
<br>
<b>Evidence-Ledger GraphRAG</b>: the graph decides what is official; the model only writes it down.<br>
<a href="https://evidence-ledger-r2.streamlit.app/">Live Streamlit App</a>
</div>
