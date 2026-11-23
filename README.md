# Evidence-Ledger GraphRAG

Agentic GraphRAG on TigerGraph for the Agentic GraphRAG Hackathon, Round 2. The system answers unseen questions
over the 3,530-document corpus. It plans its own TigerGraph queries, separates official from provisional,
superseded and unverified evidence, and says `not_in_corpus` instead of guessing. Every answer comes with
citations and a full trace whose TigerGraph steps match the query log.

```
./build.sh corpus.jsonl
./run.sh questions_public.jsonl answers_public.jsonl
./run.sh questions_hidden.jsonl answers_hidden.jsonl
```

## Architecture

```mermaid
flowchart TD
    Q[question] --> P["plan: 1 LLM call, strict JSON schema over 11 tools"]
    P --> G["ground slots against graph catalogs (TigerGraph)"]
    G -->|several candidates| D["disambiguate: small LLM call, candidates only"]
    G -->|no match| RP["one replan with the graph's observation"]
    RP --> G
    D --> X
    G -->|unique| X["installed GSQL queries with accumulators (TigerGraph)"]
    X --> R["resolver (no LLM): coverage, bounds, authority, as-of"]
    R -->|structured rows| A["render answer from rows (no LLM)"]
    R -->|prose or conflicting sources| C["compose: 1 LLM call over pinned evidence only"]
    A --> O["answer + status + citations + trace + certificate"]
    C --> O
```

### How documents become graph data (`./build.sh`)

| Corpus content | Parser | Graph data |
|---|---|---|
| 2,750 Olympic event pages (incl. 48 tournament infoboxes, 2024 / 2026 / fictional 2028) | `ledger/parse/olympic.py` | `Event` with nations/competitors/venue/date, `MEDAL` edges for every slot (gold2, silver3, bronze2), team members split from glued strings, `RESULT` edges from results tables (with DSQ rows), `PART_OF` Games, `IN_SPORT`, `OF_SERIES`, `NEXT_EDITION`/`PREV_EDITION` |
| 549 film pages | `ledger/parse/film.py` | `Film` with director(s), year, budget and gross parsed to amount and currency, `DIRECTED_BY` Person |
| 73 officeholders | `ledger/parse/office.py` | one `OfficeTerm` per numbered infobox block (office, dates, length, predecessor, successor), `HELD` |
| filmography lists in person pages | `ledger/parse/mentions.py` | `Work` + `MENTIONS{section}` edges: facts that exist only inside another article |
| 39 LA 2028 source records | `ledger/parse/source.py`, `ledger/claims.py` | `SourceRecord` (authority tier from the `Source:` document type, UTC publication time) `-ASSERTS->` typed `Claim`s `-ABOUT->` `Event`, plus `SUPERSEDES` and `DERIVED_FROM` edges |
| all prose | `ledger/parse/chunk.py` | `Chunk` (section-aware) with a 384-d vector attribute, `HAS_CHUNK` |

Claims are extracted once at build time by the LLM (strict schema, temperature 0) and cached in
`data/cache/claims_raw.jsonl`, keyed by record hash, so a rebuild costs nothing and gives identical results. The build
run that produced the cache used 41,950 input and 18,362 output tokens for all 39 records. Authority, times, event
links and supersession are computed by code, not by the model:

- **Authority** comes from the document type named on the `Source:` line, not from content or recency. Tier 1 is signed, certified or binding decisions, juries and signed logs. Tier 2 is official records: schedules, registrations, timing exports, operations records. Tier 3 is provisional boards and drafts. Tier 4 is third-party or automated copies. Tier 5 is blogs, fans, newsletters, headlines, witnesses and models.
- **Linking** is a graph join: medallist and results names, the event phrase, sport words and the venue. Echoes inherit links through shared values.
- **`DERIVED_FROM`** marks a weaker document repeating an earlier value; a copy is not a second witness. **`SUPERSEDES`** marks a stronger official record replacing a value; whole document value sets are compared, so a two-bronze register does not "contradict" a one-bronze feed.

### The agent's tools (each one is a set of installed GSQL queries; the model never writes GSQL)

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
| `read_text` | `doc_chunks`, `find_text`, `chunk_search` | passages from the grounded document (vector search only as last resort) |
| `source_claims` | `claims_for`, `source_records`, `series_events` | every claim about an LA 2028 event/person + the event article, resolved by authority and time |

Catalog queries `games_list` and `sport_list` give the planner the sports and Games that exist, so it fills slots
the graph can ground.

### How it decides what to do next

1. **Plan** (LLM call 1, `openai/gpt-oss-120b` via Groq, temperature 0, fixed seed). It sees the question, the tool table and the graph catalog, and returns a strict-JSON plan of 1–3 tool calls. The schema is the action space: `anyOf` per tool, with the arguments typed and enumerated.
2. **Ground** every slot against TigerGraph catalogs: sport names, event series (gender and numbers must agree), athletes, Games. A unique match binds. If several fit (men's vs women's, two athletes with the same surname), a **disambiguation** call sees only the question and the candidates. If nothing fits, the tool reports a problem code.
3. **Replan once** if a grounding step failed. The observation lists the problem and the nearest catalog entries. After that the verdict stands.
4. **Resolve** with no LLM. Coverage (requested editions vs editions in the corpus) decides `answered` / `partial` / `not_in_corpus`. Lists and counts come from accumulators, with the scanned bound in the certificate. Claims are filtered by as-of time (published *and* valid then), superseded claims are dropped, copies collapse, and the strongest tier-1/2 claim that is not a report, projection, witness or open inquiry is the official value. An official abstention ("could not be verified") makes the value *not established*.
5. **Render or compose.** Structured results are rendered from rows: no second LLM call, the graph's numbers verbatim. Prose answers (why/how, conflicting sources, office chains, indirect mentions) get one **compose** call over the pinned evidence only. It must follow the resolver's verdicts, and code drops any citation that is not a pinned document.

The budget is at most plan + disambiguate + replan + compose; most structured questions use exactly one LLM call.

## Honesty rules (what the system will not do)

- Count, rank or list with the model. The accumulators do it, and the certificate records the scanned bound.
- Fill a missing edition, a missing `nations` value or an absent event. Missing years become `partial`, and absent subjects become `not_in_corpus` with no citations.
- Promote a projection, estimate, witness note, provisional board or opened inquiry to an official value.
- Let a later publication override an earlier official decision because it is newer.
- Treat a missing log entry as proof that something did not happen.

## Outputs

- `answers_*.jsonl`: `qid, status, answer, explanation, citations, input_tokens, output_tokens, latency_ms, trace`, plus a `certificate`. Every TigerGraph trace step has `query`, `params`, `rows`, `ms` and the `request_id` of its line in the query log. LLM steps carry their own token counts, and the answer totals are their sums.
- `logs/tg_query_log.jsonl`: one line per TigerGraph call (UTC timestamp, request id, query, params, rows, ms, outcome).
- `results/graph_counts.json`: vertex and edge counts by type after loading.
- `metrics.json`: computed by `scripts/metrics.py` from the two answer files only.

## Setup

1. Python 3.12. Run `pip install -r requirements.txt` (exact pins).
2. In TigerGraph Savanna, create a workspace (we use TigerGraph 4.2.6 on TG-00), then **Database Secrets → Create
   Secret** for that workspace. A Savanna database secret has full GSQL rights, so it is enough to create the graph,
   load it and install the queries; no database username/password is needed.
3. Copy `.env.example` to `.env` and fill in `TG_HOST` (the workspace's `https://tg-….i.tgcloud.io` address),
   `TG_SECRET` and `GROQ_API_KEYS` (one key, or several comma-separated).
4. `./build.sh corpus.jsonl` (first build: about 5 minutes to load and 6 minutes to install the 21 queries; chunk
   embeddings are computed once and reused while the corpus is unchanged), then `./run.sh questions.jsonl answers.jsonl`.
5. Public accuracy: `python scripts/check_public.py questions_public.jsonl answers_public.jsonl`. Metrics:
   `python scripts/metrics.py answers_public.jsonl answers_hidden.jsonl metrics.json`. Artefact check (fields,
   token sums, timings, trace ↔ query-log agreement, metrics recomputation):
   `python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl --metrics metrics.json`.

Offline development and tests use the in-memory store, which implements the same queries and row shapes:
`LEDGER_BACKEND=memory`, then `python -m pytest`. Traces from that store say `"tigergraph": false`.

## Repository map

```
ledger/parse/      corpus parsers (pure functions, unit-tested)
ledger/claims.py   claim extraction (cached), graph linking, DERIVED_FROM / SUPERSEDES
ledger/graph/      schema.gsql, queries.gsql, loader, TigerGraph store (+ query log), in-memory store
ledger/agent/      planner, grounding, tools, resolver, renderer, compose, pipeline
ledger/eval/       public checker
scripts/           build_graph.py, run.py, check_public.py, metrics.py
docs/              ARCHITECTURE.md (design and evidence)
```
