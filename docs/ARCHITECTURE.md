# Round 2 architecture: Evidence-Ledger GraphRAG on TigerGraph

Status: **proposal, 2026-11-22**, before any Round 2 code. Evidence for every design choice is in
`docs/WORKLOG.md` (what I ran and what it showed) and `docs/research/` (problem statement, papers,
competitors, TigerGraph platform notes). Deadline 29 Nov 2026 23:59 IST.

## 0. The design in one paragraph

Documents become a typed TigerGraph graph at build time: events with **all** medals as edges (including second
bronzes and split team members), films with parsed money, office terms as their own vertices, mentions from
filmography lists, and the 39 LA 2028 source records as **ranked, time-stamped claims**. At question time one
LLM call writes a **typed plan** over ~14 installed GSQL tools (no question regexes, no LLM-written GSQL). Every
slot the planner fills is **grounded against graph catalogs** (event names, athletes, games, films, offices),
returning candidates rather than guesses. The tools aggregate *inside* TigerGraph (`SumAccum`, `MapAccum`,
`HeapAccum`, `SetAccum`) and return a **structural bound** with their rows. A deterministic **resolver** decides
`answered` / `partial` / `not_in_corpus`, enforces authority and as-of rules for claims, and renders structured
answers with no further LLM call. A second LLM call happens only when the answer *is* prose (a "why", a conflict
explanation), and it sees only the chunks or claims the graph pinned. Every step is written to the trace and to
an append-only TigerGraph query log as it happens.

```mermaid
flowchart TD
    Q[question] --> P["plan (LLM call 1, strict JSON schema)"]
    P --> G["ground slots: resolve_* catalog queries (TigerGraph)"]
    G -->|ambiguous| D["disambiguate (small LLM call, candidates only)"]
    D --> X
    G -->|unique| X["execute tools: installed GSQL with accumulators (TigerGraph)"]
    G -->|subject absent from every catalog + mention search empty| N[not_in_corpus]
    X --> R["resolver (no LLM): coverage, bound check, authority, as-of"]
    R -->|structured shape| A["render answer from rows"]
    R -->|prose shape or conflict| C["compose (LLM call 2) over pinned chunks / claims only"]
    R -->|tool empty or error| RP["one replan with observation"] --> G
    A --> O["answer + status + citations + trace + certificate"]
    C --> O
```

## 1. Why this shape (from the evidence)

| Finding (WORKLOG §) | Consequence |
|---|---|
| Structured public answers are reproduced **exactly** by deterministic infobox operations (§2.2) | Counting, ranking, listing and trends must be graph operations; the LLM never counts |
| Brief rule 4 bans regexes on question wording and question IDs (§1) | The router is an LLM plan over tools; regexes stay only in *corpus* parsing |
| `gpt-oss-120b` low effort with strict schema: valid, deterministic, ~0.9 s, ~470 tokens on a small catalog (§4) | One plan call is affordable on every question; strict schema removes malformed plans |
| All probed models dropped "men's" from the event phrase (§4) | Grounding returns candidates; gender/season/year conflicts trigger disambiguation, never a silent pick |
| In 5 of 12 source-record storylines the newest document is the least reliable (§2.3) | Authority by document type, then effective time. Never "latest wins" (rejects naive T-GRAG/Graphiti invalidation) |
| LLM-only claim extraction ~80% right (§6) | Hybrid build-time extraction: deterministic headers + authority table + LLM bodies + graph linking + corpus tests |
| Invented answers score 0, extra list items are penalised (brief) | `not_in_corpus` and `partial` are resolver outcomes computed from coverage, not LLM moods |
| Efficiency is 10% and reasoning tokens count (§4) | Zero generation calls for structured answers; prose calls see ≤ ~1.5k pinned tokens |

## 1b. What the literature supports (`docs/research/papers.md`, 63 arXiv ids verified)

| Principle | Evidence | Where it lands here |
|---|---|---|
| Resolve conflicts by deterministic rules over **typed** claims, not LLM debate | DRAGged into Conflicts (2506.08500): telling the model the conflict type helps ~24 pts, but LLMs classify it only 54–65% right; debate ≈ 5× tokens | Conflict type and authority are computed at build time and by the resolver; compose only words the result |
| Copies add zero support; repetition flips LLM source preference | Whose Facts Win? (2601.03746) | `DERIVED_FROM` edge collapses a republished claim onto its origin (blog → provisional board) |
| Bi-temporal, append-only claims with typed operators as agent tools, validated JSON plan, trace verifier, truncation guard | TGMS (2607.10265); Zep/Graphiti (2501.13956) for the 4-timestamp edge but **not** its newest-wins invalidation | Claim vertex: `valid_from/valid_to` (world) + `published_utc` (source); `claims_about` is the typed operator |
| Installed queries + one-shot plan beat generated queries; a wrong generated query returns 0 rows that look like "not in corpus" | text-to-Cypher comparisons in the scan | No LLM-written GSQL; zero rows from a grounded tool ≠ zero rows from a bad query |
| Lists/counts by enumeration in the DB, checked against stored counts; hand-written schema beats inferred | S-RAG (2511.08505) | Accumulator tools return bound + missing-field counts; schema is hand-designed |
| Sufficiency decision separate from generation; models hallucinate instead of abstaining | Sufficient Context (2411.06037) | Status machine decides `not_in_corpus`/`partial` before any compose call |
| Plan once with references, then execute (fewer tokens than interleaved ReAct) | ReWOO (2305.18323) | `$1.field` references inside one plan |
| Even "deterministic" LLM settings vary accuracy | scan §repeatability | Deterministic resolver, result digests, extraction cache, run-twice diff |
| Keep hedged sentences ("can neither confirm nor rule out") as evidence | scan §abstention | `explicit_abstention` claims outrank unofficial estimates for "what is official" |

Where the literature is silent (our decisions, stated in the README): the authority order of these specific
document types; the default reference time when a question gives none (**the latest effective state in the
corpus**, i.e. "current"); the mapping of evidence states to answered/partial/not_in_corpus (§6); population typing
(registered vs started vs badge scans); that Olympic credit is fixed by the entry NOC at event time (a separate
attribute from later sporting nationality); and republication detection (a record that quotes another record's
time or version is `DERIVED_FROM` it).

## 2. Build: how documents become graph data (`./build.sh corpus.jsonl`)

Pure functions per document (unit-tested on corpus fixtures), then one bulk load.

1. **Parse** each doc by infobox kind:
   - *Olympic event* (2,702) and *Olympic tournaments* (48, tennis/football/handball/water polo/field hockey/
     ice hockey/rugby: `champion`/`winners`/`champion_other`/`second`/`third` normalised to medal slots). Title is
     authoritative for sport/year/season/event. Medal slots: `gold`, `gold2`, `silver`, `silver2`, `silver3`,
     `bronze`, `bronze2` with their NOC fields (`goldNOC`, `bronzeNOC2`, `bronze2NOC` variants).
   - **Team split**: if the event is a team event (`teams` field, `N teams`/`(N boats)` competitors, or a
     team/relay/doubles/pairs/sculls/synchro name; this is corpus parsing), split the member string on `, `, ` / `,
     and lower→upper case joins with a Mc/Mac/De/Van guard, and strip a glued NOC prefix. Each member gets a
     `MEDAL` edge with `team=true`; the team NOC is the slot's NOC.
   - **Results tables** (`Rank | Athlete | Nation | ...`, 2,621 docs): `RESULT` edges with rank, mark, and DSQ/
     DNF/DNS flags. Gives careers and fourth places, and the "originally finished first" fact.
   - *Film* (549): director(s) split, release year, `budget`/`gross` parsed to (amount, currency, unit), with
     ranges kept as min/max and the raw string retained.
   - *Officeholder* (73): one `OfficeTerm` per numbered block (and the unnumbered block), with office title
     normalised (`72nd Governor of Maine` → office `Governor of Maine`, ordinal 72), start/end dates, computed
     length, and predecessor/successor names linked to `Person` vertices when that person has a document.
   - *Person/other*: `Person` vertex; filmography lists (`Films directed by X`, `Filmography`, `Selected
     filmography`) become `MENTIONS` edges from the document to a `Work` vertex keyed by `title (year)`, with the
     section heading as the relation (this is how "who directed Cocoon" is answered without a Cocoon article).
   - *Source records* (39): header → `source_descriptor`, `published_at` (UTC + original offset). Body → claims.
2. **Claims** (source records, plus LA28 `Medal reallocation` sections): one LLM extraction per document
   with strict schema, temperature 0, cached in `data/cache/claims.jsonl` keyed by doc hash, so a rebuild
   spends nothing and is bit-identical. Authority tier comes from a **published, unit-tested table over the
   `Source:` descriptor** (signed/certified/binding/jury/official log → tier 1; schedule/registration/timing
   export/entry certificate/gate system → 2; provisional board/draft → 3; legacy feed/aggregator/automated
   email/tourism/third-party feed → 4; blog/fan/newsletter/headline/volunteer/voice note/coaching model → 5).
   Linking to events: athlete and venue names in the claim matched against `RESULT`/`MEDAL`/`HELD_AT` of 2028
   events (graph join), LLM link as tie-breaker. `SUPERSEDES` edges only where a document says so ("replaces
   draft v0.7", "preliminary order had third and fourth interchanged", "rescheduled under the bulletin").
3. **Chunks + embeddings**: ~25k chunks (section-aware, ~250 tokens), local `all-MiniLM-L6-v2` (384-d, as in
   Round 1) stored as a TigerGraph vector attribute. Catalog names (event titles, athletes, films, offices) also
   get name embeddings for grounding.
4. **Load + install + count**: create schema, upsert in batches, install queries, print vertex/edge counts by
   type to `results/graph_counts.json` (submission item 7).

### Schema (v2)

```
Vertices
  Document(doc_id PK, title, kind, synthetic BOOL, approx_tokens)
  Chunk(chunk_id PK, doc_id, ordinal, section, text, emb VECTOR(384, COSINE))
  Games(id PK "2024 Summer", year, season, aliases LIST<STRING>)      # aliases from titles/cities in corpus
  Sport(name PK)   Series(key PK sport|event|season, sport, event_name, season, name_emb VECTOR)
  Event(doc_id PK, sport, event_name, year, season, venue, date_text, competitors INT, competitors_raw,
        nations INT, is_team BOOL, win_value, has_nations BOOL)
  Athlete(name PK)  NOC(code PK)  Venue(name PK)
  Film(doc_id PK, title, year, budget_min, budget_max, budget_ccy, gross_min, gross_max, gross_ccy)
  Person(name PK, doc_id)  Office(name PK)  OfficeTerm(id PK, person, office, ordinal, start, end, days)
  Work(key PK "title (year)", title, year)                              # mentioned-only works
  SourceRecord(doc_id PK, descriptor, authority INT, published_epoch INT, published_iso STRING)
  Claim(id PK, attribute, value, population, status, epistemic_basis /* measured|modeled|estimated|reported */,
        valid_from_epoch INT, valid_to_epoch INT, refers_to_epoch INT, extraction_conf FLOAT, quote)
  # Times are INT epoch seconds (UTC) + the original ISO string: Min/MaxAccum do not support DATETIME.

Edges
  Event -PART_OF-> Games, Event -IN_SPORT-> Sport, Event -OF_SERIES-> Series, Event -HELD_AT-> Venue
  Event -PREV/NEXT-> Event
  Event -MEDAL{colour, slot, noc, team BOOL}-> Athlete         # gold/silver/bronze, second bronzes, ties
  Event -RESULT{rank, mark, flag}-> Athlete                    # results tables incl. DSQ
  Athlete -REPRESENTED{year}-> NOC
  Film -DIRECTED_BY-> Person, Document -MENTIONS{relation, section}-> Work/Person/Film
  Person -HELD-> OfficeTerm -OF_OFFICE-> Office, OfficeTerm -PRECEDED_BY-> Person, -SUCCEEDED_BY-> Person
  SourceRecord -ASSERTS-> Claim -ABOUT-> Event/Athlete, Claim -SUPERSEDES-> Claim, Claim -DERIVED_FROM-> Claim
  Document -HAS_CHUNK-> Chunk, Event/Film/Person/SourceRecord -DESCRIBED_BY-> Document
```

## 3. The agent's tools (installed GSQL queries; the model never writes GSQL)

> **As built (22 Nov):** the table below was the design. The implementation consolidated it into 11 agent tools
> over 21 installed queries: `event_results`, `sport_events`, `extreme_event`, `medal_table`, `repeat_winners`,
> `athlete_medals`, `films`, `office_terms`, `mentions`, `read_text`, `source_claims`. The README has the
> as-built table. ReWOO-style `$1.field` references were replaced by a `follow` argument on `office_terms`
> (the only multi-hop chain in the question styles) plus the single replan.

| Tool | Engine work | Returns (+ bound) |
|---|---|---|
| `resolve_games(text)` | match year/season/aliases | Games candidates |
| `resolve_series(sport?, event_text, season?)` | normalised + vector name match over Series | ranked candidates with scores |
| `resolve_entity(text, kinds)` | Athlete/Film/Person/Office/Venue name match + vector | candidates by type |
| `event_facts(event_ids)` | attributes + medals + prev/next | rows |
| `series_trend(series, measure)` | one row per edition; `MaxAccum`/`MinAccum` with year, nulls excluded and counted | rows, editions_total, editions_with_value |
| `group_medals(sport?, games, colour, by=noc/athlete, individual_only?)` | `MapAccum<STRING,SumAccum<INT>>` + `HeapAccum` top | ranked groups, events_scanned |
| `list_events(sport?, games, noc?, colour?)` | `SetAccum` of events with medallist | full list, count |
| `extreme_event(sport, games, measure, min/max)` | `HeapAccum(1)` over events with the measure | winner row, events_scanned, events_with_value |
| `repeat_winners(sport?, season?, colour, min_times, individual_only?)` | `MapAccum<athlete|series, SetAccum<year>>` | rows, series_scanned |
| `athlete_record(athlete, colours?, games?)` | MEDAL (+RESULT on request) edges | rows |
| `multi_medal(games, colour, min_n)` | `SumAccum` per athlete | rows |
| `hop_edition(series or event, direction)` | PREV/NEXT | event |
| `film_query(director?, year_lt/gt?, metric?, order?)` | filters + ratio where both values share a currency | rows, films_with_metric |
| `office_terms(person?, office?)` | terms, predecessor/successor, durations | rows |
| `mentions(name)` | MENTIONS edges + exact-string chunk scan | mentioning docs with section/relation |
| `claims_about(event/athlete, attribute?, as_of?)` | claims ordered by authority, effective time; supersession chain | claims with source tier/time/quote |
| `doc_passages(doc_id, query_vec, k)` | vector search restricted to one pinned document | top chunks |
| `search_passages(query_vec, k, filters)` | global vector search (last resort, never for lists) | chunks |

The planner's action space is exactly this table, expressed as a strict JSON schema. Plans can chain steps by
reference (`"athlete": "$1.predecessor"`, ReWOO-style) so multi-hop questions (predecessor of the predecessor)
are one plan, not a loop of calls.

## 4. How the agent decides what to do next

1. **Plan** (LLM call 1). Input: the question, the tool catalog, and a few *invented* examples (no public or
   hidden questions). Output: `answer_shape` (scalar | list | series | record | explanation | claim_report),
   `steps[]` (tool + args, refs allowed), `requested_slots` (e.g. the years the question enumerates), `demand`
   (`official` | `report_claims` | `explain`), optional `as_of`.
2. **Ground** every text argument with a `resolve_*` query. Unique high-score match → bind. Several plausible
   (men's/women's, Caleb/Tyler Tolliver, 2026 vs 2022) → **disambiguate**: a small LLM call that sees only the
   question and the candidate list and must pick one or say none. No match anywhere and `mentions()` empty →
   subject not in corpus.
3. **Execute** the plan's tools in order (TigerGraph). Each call is logged before and after.
4. **Resolve** (no LLM): compare `requested_slots` with returned coverage (missing years → `partial` with the
   missing list), check `structural_bound == evidence_set_size` for lists/aggregates, apply claim rules (below).
5. **Replan once** if a tool errored, a grounding step failed, or a required slot came back empty, with the
   observation (`no event named X at 2028 Summer; nearest: …`). After that, the resolver's verdict stands.
6. **Render or compose**. Structured shapes render deterministically from rows (JSON answer + one-line
   explanation template). Prose shapes call **compose** (LLM call 2) over the pinned passages/claims only, with
   a strict schema `{status, answer, explanation, citations ⊆ pinned_doc_ids}`; citations outside the pinned set
   are dropped by code.

Budget: ≤ 1 plan + ≤ 1 disambiguate + ≤ 1 replan + ≤ 1 compose. Most structured questions use 1 call.

## 5. Claims, time and authority (the Round 2 core)

Resolver rules, in order, for a question about attribute *a* of subject *s* (optionally at time *t*):

1. Collect every claim on (*s*, *a*) from `claims_about`, plus the event article's own value as a tier-1.5
   claim (the infobox of a fictional event article is the organisers' record; it agrees with signed decisions in
   every public case). The bound is the number of claims; the certificate lists them all.
2. Normalise times to UTC before comparing (18:30 PDT ≡ 01:30 UTC next day: same instant, not a conflict).
3. Separate **populations**: registered entries vs starters vs nations vs badge scans are different attributes,
   so "42 vs 40" is not a conflict once populations are typed.
4. Drop claims whose validity interval (`valid_from_utc`, `valid_to_utc`) does not contain *t* (as-of; default *t*
   = the latest state in the corpus). Publication time never moves a validity time.
5. Collapse `DERIVED_FROM` copies onto their origin (a reprint is not a second witness). Winner = explicit
   `SUPERSEDES` first, then highest authority tier, then later `valid_from_utc`.
6. Status of the returned value: `official` (tier 1–2 measurement/decision), `provisional`, `projected`,
   `unverified`, or `abstained` (a tier-1/2 record that says it could not establish the fact).
7. `demand=official` and the best claim is projected/unverified/abstained → `not_in_corpus` for the official
   value, and the explanation names the weaker claims that were refused. `demand=report_claims` → list every
   claim with its status (answer `partial` when nothing is confirmed).
8. Absence of a record is never converted into a negative fact unless a tier-1/2 document asserts the negative.

## 6. Status machine (the renderer cannot override it)

| Situation | status | citations |
|---|---|---|
| Every requested slot filled; lists match their bound | `answered` | docs of winning rows/claims (+ losing claims when the explanation depends on them) |
| Some requested slots present, others absent (e.g. a named edition with no event doc) | `partial` | docs for the present slots; answer names the missing ones |
| Subject not in any catalog and no mention | `not_in_corpus` | `[]` |
| Subject present, asked attribute absent (Cocoon box office) or only non-official claims for an official demand | `not_in_corpus` | documents inspected that mention the subject |

## 7. Trace, query log, metrics (repeatability 15%)

- Trace entries are appended by the executor as each step runs: `{step, tool, tigergraph, query, params, rows,
  input_tokens, output_tokens, ms}`. Token totals are summed from steps; latency is wall clock from receipt.
- `logs/tg_query_log.jsonl`: one line per RESTPP call with UTC timestamp, request id, query, params, rows, ms,
  HTTP status, written by the TigerGraph client wrapper (the brief accepts a client request log). If the
  workspace is local, the RESTPP log is also exported.
- `metrics.json` computed only from the two answer files by `scripts/metrics.py`; public accuracy from a
  field-level checker (list extras count as errors), method stated in the file.
- Determinism: temperature 0, fixed seed, strict schemas, cached build-time extraction, pinned model ids,
  `uv.lock`/exact pins, `.env.example`. A run writes a `run_manifest.json` (git sha, model ids, corpus hash).
- `git tag round2-submission` on the commit that produced both answer files.

## 8. Efficiency targets

| Question kind | LLM calls | Target tokens | Target latency |
|---|---|---|---|
| Structured (lists, counts, trends, careers, lookups) | 1 plan | ≤ 2.0k | ≤ 2.5 s |
| Ambiguous grounding | + 1 disambiguate (~400 tokens) | ≤ 2.5k | ≤ 3.5 s |
| Why / conflict / partial explanation | plan + compose | ≤ 4.0k | ≤ 5 s |

The brief's example run is ~3.2k tokens and ~4.8 s per question; the aim is to beat it on both sets.

## 9. Ops: where TigerGraph runs (decision needed)

Savanna org credits are exhausted (WORKLOG §5). Options:

| Option | For | Against |
|---|---|---|
| A. Savanna with new credits (payment method, or hackathon credits via organisers' Discord) | What organisers expect; Round 1 tooling works | Auto-suspend risk during the live call; RESTPP log access via UI only; spend |
| B. TigerGraph Community Edition 4.x in local Docker | Free; no suspend; full `gadmin` logs for item 6; lowest latency | 15.4 GB RAM and 13 GB free on C: are tight; first install time; must screen-share from this laptop |

Either way the code talks to one `TigerGraphClient` interface (host, token, logging), and an in-memory backend
with the same tool contract runs the unit tests and development until the database is up.

Platform facts that shape the client and scripts (`docs/research/tigergraph.md`, from docs, not yet run live):

- Pin `pyTigerGraph==2.0.5` (2.0.0–2.0.3 sent requests unauthenticated after `getToken()`; 2.0.4 is installed
  locally). Connect with `host`, `graphname`, `gsqlSecret`; call `getToken()` once; a `tgcloud` host routes to 443.
- **Query log**: Savanna's workspace log is Enterprise-only and there is no `gadmin` access, so the client
  request log is the primary item-6 artefact. The wrapper writes the log line and the trace step from the same
  record; `getStatistics(seconds=60)` is polled during runs as server-side corroboration. On local Docker the
  RESTPP log is exported too.
- **Auto-suspend is locked on for free-tier Savanna**; after resume the first request can 502 during warm-up.
  `run.sh` does a warm-up loop with retry before the first question, and a keepalive installed query runs every
  few minutes during the live call.
- **Maintenance** runs every 4 weeks, Sundays 20:00–22:00 workspace time, up to 2+ hours. 29 Nov is a Sunday:
  the hidden run and the tag happen on Saturday 28 Nov, never on deadline evening.
- Install all queries in one `INSTALL QUERY` after the schema is final (installs block query execution, one at
  a time). Never use interpreted queries for tools (no `ORDER BY`/aggregates there). Pass `timeout=` explicitly
  (default 16 s).
- `build.sh` waits for `getVectorIndexStatus()` = ready; unindexed vectors are silently skipped by `vectorSearch`.
- Accumulator syntax to use: `MapAccum<STRING, SumAccum<INT>> @@m; @@m += (k -> 1);`,
  `HeapAccum<Tup>(N, f DESC)` with a declared `TYPEDEF TUPLE`, `.resize(k)` for parameter sizes; set params as
  JSON lists over POST.
- The official TigerGraph MCP server (69 tools, ~29k tokens of tool schema, no args/rows in its log) is useful
  for development only, not at answer time.

## 9b. Lessons from the Round 1 field (`docs/research/competitors.md`)

No competitor or the organisers' reproduction repo has commits since 20 Nov, so nothing below is Round 2 work.

- **How the organisers review** (their rebuild of antcybersec, `devanshu-tg/agentic-graphrag-repro`): they rebuild
  from the README, check that a benchmark never silently skips a question, ask whether the agent is "really
  agentic" (they called it "mostly a smart router"), credit recovery the agent chose by itself, and marked an
  answer wrong for "fixing" a typo in the corpus. Consequences here:
  - the agent's own decisions must be visible in the trace: grounding candidates, disambiguation, executor
    **problem codes** (`no_match`, `ambiguous`, `empty_rows`, `bound_mismatch`, `missing_years`) that drive the
    replan (occam `plan.py` pattern), not a fixed pipeline;
  - the run harness fails loudly if any question is skipped and writes a line for every qid;
  - names and values are returned **verbatim from the corpus** (e.g. a truncated results-table name stays
    truncated); the LLM never normalises facts.
- **Adopt**: claim + `SUPERSEDES` layer with a written source policy (nirmal `agr/temporal.py`, antcybersec
  `authority_score`/`find_conflicts`); a grounding gate that releases "unknown" per list item; GSQL aggregates that
  **count missing fields** (`@@unknown`, occam `count_above`) so the certificate can say "18 of 48 events have
  `nations`"; trace steps that are the literal TigerGraph call; run twice and diff + run manifest (nirmal,
  stellium `evaluate.py`); vector search scoped to graph-selected docs for "why".
- **Avoid**: any regex tier on the question (occam tier 0, tusharkkp, rsvr76); "repairing" tool arguments from the
  question text (utgarg even hard-codes benchmark values); reading `qtype`/gold doc ids at answer time; plan or LLM
  caches keyed on question text (looks like stored answers); **silent** provider fallback (rsvr76 returns a
  "simulated" string when providers fail; here a provider failure is a trace step and an error status);
  Python-side aggregation over cached vertices (leaves no TigerGraph log line); tool enums named after Round 1
  question shapes.
- Signal: the Stellium author's new FalkorDB project `simon-derock/constellation` (pushed 21 Nov) uses a named
  query catalogue, versioned claims with `valid_from`/`valid_to` + `SUPERSEDES`, and SHA-256 result hashes for
  replay. Expect a strong competitor with the same core idea; our edge has to be authority-by-source-type,
  population typing, abstention handling, and in-engine aggregates with missing-field counts.

## 10. What not to build

- RAG/GraphRAG baselines, Jev, a hosted SaaS, Langfuse. Not scored; they cost days.
- LLM-written GSQL; open ReAct loops; multi-agent debate; reflection loops on structured questions.
- Any regex, keyword list or few-shot example built from public or hidden question text.

## Appendix A. Coverage: public questions → tools

| Public qids | Style | Tools (after grounding) | Resolver shape |
|---|---|---|---|
| 001, 002, 032 | repeat winners | `repeat_winners` (002 with `individual_only`) | list |
| 003 | complete list | `list_events(noc, colour=gold)` | list, bound = events matched |
| 004, 029, 036 | winners for named editions | `resolve_series` → `event_facts` per requested year | list; missing year → `partial` (029) |
| 005, 017 | film filters / ratios | `film_query` | list / scalar |
| 006, 007, 033, 008 | counts and comparisons | `group_medals(by=noc)` / distinct NOCs | record |
| 009–012 | trends | `series_trend(measure=nations)` | series + max/min year |
| 013–016, 034 | athlete careers | `athlete_record` (016 `individual_only`, colour gold) | list |
| 018, 019 | officeholder chains | `office_terms` chained by reference | list |
| 020–024 | why (article text) | `event_facts` → `doc_passages` → compose | explanation |
| 025–027, 035 | within-sport extremes | `extreme_event` (nulls excluded, scanned counts reported) | record |
| 028 | absent event | `resolve_series` finds no 2028 doc for that event | `not_in_corpus` |
| 030, 031 | indirect evidence | `mentions` (031: attribute absent → `not_in_corpus`) | scalar / abstain |
| 037 | edition hop | `hop_edition(next)` → `event_facts` | scalar |
| 038 | lookup | `event_facts` (competitors) | scalar |
| 039–050 | sources that disagree / change | `claims_about` (+ `as_of`, demand) → resolver → compose | claim report |

Hidden set (checked only for *style* coverage, no answers computed): every hidden question maps to the same
tool set. The only shape not exercised by a public question is "athletes with ≥ N golds at one Games", covered
by `group_medals(by=athlete, min_n)`. Several hidden questions need tournament-infobox parsing, numbered office
terms with durations, and an as-of claim query — all in §2–§5.

## 11. Seven-day plan

| Day | Deliverable | Gate |
|---|---|---|
| Sun 22 | This design; research notes; repo `clauder2` initialised | user approval + TigerGraph decision |
| Mon 23 | Parsers (events+tournaments+team split+results tables, films, offices, mentions, source headers) + in-memory backend + corpus tests | public structured answers reproduced offline |
| Tue 24 | Claim extraction cache + authority table + graph linking + resolver rules; schema + loader + install on TigerGraph | 39-record corpus tests green; counts printed |
| Wed 25 | GSQL tools with accumulators; planner schema + grounding + disambiguate + replan; trace + query log | 10 public questions end-to-end on TigerGraph |
| Thu 26 | Compose for prose/conflicts; status machine; public 50 run; checker; error analysis (no question-specific fixes) | public accuracy measured; paraphrase set passes |
| Fri 27 | `build.sh`/`run.sh` from clean clone; lockfile; metrics; README with architecture diagram | clean-machine rebuild works |
| Sat 28 | Freeze; hidden run on tagged commit; save query log; demo rehearsal with invented questions | tag pushed |
| Sun 29 | Buffer + live-call rehearsal; submit before 23:59 IST | submitted |
