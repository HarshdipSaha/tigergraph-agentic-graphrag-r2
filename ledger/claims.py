"""Claim layer: source records -> typed, time-stamped, authority-ranked claims linked to events.

Division of labour (see docs/ARCHITECTURE.md §2 and §5):
- deterministic: header parse, UTC times, authority tier (ledger.parse.source), event linking (graph joins on
  athlete names, event phrases, sport words and venues), DERIVED_FROM and SUPERSEDES edges;
- LLM (build time only, cached, temperature 0): turning each record's sentences into claims with a fixed
  attribute vocabulary, a status and an epistemic basis. The model never decides authority or links.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from ledger.model import Claim, Event, SourceRecord
from ledger.text import fold, tokens

ATTRIBUTES = [
    "gold", "silver", "bronze", "rank_1", "rank_2", "rank_3", "rank_4", "result_order_status", "venue", "start_time",
    "finish_time", "split_time", "competitors_started", "registered_entries", "nations", "badge_scans",
    "olympic_noc_credit", "sporting_nationality", "equipment_status", "start_permission", "penalty",
    "stoppage_occurred", "stoppage_duration", "family_relation", "athlete_identity", "schedule_change", "other",
]
FAMILY = {"gold": "rank_1", "rank_1": "rank_1", "silver": "rank_2", "rank_2": "rank_2", "bronze": "rank_3",
          "rank_3": "rank_3"}
STATUSES = ["decision", "official_record", "provisional", "draft", "inquiry_opened", "projection", "unverified",
            "secondary_report", "abstention", "scheduled"]
BASES = ["decided", "measured", "registered", "scheduled", "observed", "reported", "modeled", "estimated", "none"]

EXTRACT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["claims"],
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["subject", "event_text", "attribute", "value", "population", "status", "basis",
                     "effective_time", "refers_to_time", "quote"],
        "properties": {
            "subject": {"type": "string"},
            "event_text": {"type": ["string", "null"]},
            "attribute": {"type": "string", "enum": ATTRIBUTES},
            "value": {"type": ["string", "null"]},
            "population": {"type": ["string", "null"]},
            "status": {"type": "string", "enum": STATUSES},
            "basis": {"type": "string", "enum": BASES},
            "effective_time": {"type": ["string", "null"]},
            "refers_to_time": {"type": ["string", "null"]},
            "quote": {"type": "string"},
        }}}}}

EXTRACT_SYSTEM = """You turn ONE short source record into claims. Record what THIS document asserts and in what
capacity. Never use outside knowledge and never judge whether a claim is true.

Rules:
- Make one claim for every fact the document asserts, including rules it states (e.g. how results are credited),
  every number, every time, every name in an order, and every statement that something is unknown or unverified.
- attribute: pick from the enum. A medal colour if the document awards a medal; rank_N for a displayed or
  confirmed order; competitors_started for athletes who actually started; registered_entries for entry slots;
  badge_scans for access-control counts; olympic_noc_credit for which NOC an Olympic result is credited to;
  sporting_nationality for an athlete's federation/nationality; start_permission/penalty/equipment_status for
  inquiries and rulings; stoppage_occurred/stoppage_duration for pauses; split_time/finish_time for timing.
  Put several medallists of the same colour in one value separated by "; ".
- value: the asserted value exactly as written (names with NOC codes if given). null when the document says the
  value does not exist, is missing, or could not be established.
- population: what a number counts, in the document's words (e.g. "athletes who started", "entry slots").
- status: decision (a ruling or confirmed result); official_record (an operational record, schedule,
  registration or measurement export); provisional (marked provisional or preliminary); draft; inquiry_opened
  (a query or review opened, no outcome); projection (modeled or computed estimate); unverified (witness or
  estimate that is not verified); secondary_report (repeats or summarises other information, e.g. blogs,
  newsletters, headlines, aggregators, emails, tourism pages); abstention (the document says it could not
  confirm, verify, certify or record the value); scheduled (a planned time or place).
- basis: how the document knows: decided, measured, registered, scheduled, observed, reported, modeled,
  estimated, or none.
- effective_time: ISO 8601 with the document's UTC offset when the document says when the fact takes effect or
  is valid from (e.g. "takes effect at 22:15 PDT on 23 July 2028" -> "2028-07-23T22:15:00-07:00"). Else null.
- refers_to_time: ISO 8601 for the moment the content describes if different from publication (e.g. a board
  photographed at 21:07). Else null.
- event_text: the competition as written in the document (e.g. "women's 10 m air pistol"), or null.
- quote: the exact sentence or fragment the claim comes from."""


def record_hash(rec: SourceRecord) -> str:
    return hashlib.sha256((rec.doc_id + "\n" + rec.title + "\n" + rec.body).encode("utf-8")).hexdigest()[:16]


def extract_raw(llm, rec: SourceRecord) -> tuple[list[dict], int, int]:
    user = f"Title: {rec.title}\nSource: {rec.descriptor}\nPublished: {rec.published_iso}\n\n{rec.body}"
    r = llm.json(EXTRACT_SYSTEM, user, EXTRACT_SCHEMA, "claims", max_tokens=3000)
    return r.data.get("claims", []), r.input_tokens, r.output_tokens


def load_cache(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["doc_id"]] = row
    return out


def extract_all(llm, records: list[SourceRecord], cache_path: Path, log=print) -> tuple[dict[str, list[dict]], dict]:
    """Return raw claims per record, using the cache when the record hash matches."""
    cache = load_cache(cache_path)
    out: dict[str, list[dict]] = {}
    stats = {"cached": 0, "extracted": 0, "input_tokens": 0, "output_tokens": 0}
    changed = False
    for rec in records:
        h = record_hash(rec)
        row = cache.get(rec.doc_id)
        if row and row.get("hash") == h:
            out[rec.doc_id] = row["claims"]
            stats["cached"] += 1
            continue
        if llm is None:
            raise RuntimeError(f"claim cache miss for {rec.doc_id} and no LLM available")
        claims, ti, to = extract_raw(llm, rec)
        out[rec.doc_id] = claims
        cache[rec.doc_id] = {"doc_id": rec.doc_id, "hash": h, "claims": claims, "input_tokens": ti, "output_tokens": to}
        stats["extracted"] += 1
        stats["input_tokens"] += ti
        stats["output_tokens"] += to
        changed = True
        log(f"  extracted {rec.doc_id}: {len(claims)} claims ({ti} in / {to} out)")
    if changed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for doc_id in sorted(cache):
                f.write(json.dumps(cache[doc_id], ensure_ascii=False) + "\n")
    return out, stats


# ---------------------------------------------------------------- linking (graph joins, deterministic)

def _contains_phrase(hay: list[str], needle: list[str]) -> bool:
    hs = set(hay)
    return bool(needle) and all(t in hs for t in needle)


def _value_tokens(v: str) -> frozenset[str]:
    return frozenset(t for t in tokens(v) if t not in ("pdt", "utc", "cet", "2028", "2029"))


def link_records(records: list[SourceRecord], raw: dict[str, list[dict]], events: list[Event]) -> dict[str, list[str]]:
    """Attach each record to the event(s) it is about, scored on graph facts of each candidate event:
      +3 per medallist's full name found in the record, +2 per results-table-only full name;
      +1 if the sport is named (or a distinctive sport word, e.g. "table" for table tennis);
      +2 per medallist surname (when the sport is named) not already matched in full;
      +2 if every non-gender token of the event name appears and the record's gender words do not contradict it,
         +1 more if that phrase fits exactly one candidate event;
      +1 if the venue's first two words appear.
    The record links to every event with the top score (ties are kept: a record about two athletes links to both
    events), if that score is >= 3. Records left unlinked inherit the links of a linked record that asserts the
    same value (an echo or reprint), compared token-wise so "15 July 18:30" matches "15 July 2028, 18:30 PDT"."""
    cands = [e for e in events if e.synthetic]   # the source records describe the (synthetic) LA 2028 Games
    medal_names = {e.doc_id: {fold(m.athlete) for m in e.medals if len(m.athlete) > 3} for e in cands}
    result_names = {e.doc_id: {fold(r.athlete) for r in e.results if len(r.athlete) > 3} - medal_names[e.doc_id]
                    for e in cands}
    texts = {}
    for rec in records:
        extra = " ".join((c.get("event_text") or "") for c in raw.get(rec.doc_id, []))
        texts[rec.doc_id] = fold(rec.title + " " + rec.descriptor + " " + rec.body + " " + extra)

    def phrase_ok(toks: list[str], e: Event) -> bool:
        ev = tokens(e.event_name)
        g = [t for t in ev if t in ("men", "women", "mixed")]
        core = [t for t in ev if t not in ("men", "women", "mixed")]
        rec_g = {t for t in toks if t in ("men", "women", "mixed")}
        if g and rec_g and g[0] not in rec_g:
            return False
        return _contains_phrase(toks, core) if core else bool(g and g[0] in rec_g)

    links: dict[str, list[str]] = {}
    for rec in records:
        t = texts[rec.doc_id]
        toks = tokens(t)
        tokset = set(toks)
        phrase = {e.doc_id for e in cands if phrase_ok(toks, e)}
        scores: dict[str, int] = {}
        for e in cands:
            full_m = {n for n in medal_names[e.doc_id] if n in t}
            full_r = {n for n in result_names[e.doc_id] if n in t}
            s = 3 * len(full_m) + 2 * len(full_r)
            sport_words = [w for w in tokens(e.sport) if len(w) >= 5]
            sport_hit = fold(e.sport) in t or any(w in tokset for w in sport_words)
            if sport_hit:
                s += 1
                matched = {n.split()[-1] for n in full_m | full_r}
                s += 2 * len({n.split()[-1] for n in medal_names[e.doc_id]
                              if len(n.split()[-1]) >= 5 and n.split()[-1] in tokset} - matched)
            if e.doc_id in phrase:
                s += 2 + (1 if len(phrase) == 1 else 0)
            vt = fold(e.venue.split(",")[0]).split()
            if len(vt) >= 2 and " ".join(vt[:2]) in t:
                s += 1
            if s:
                scores[e.doc_id] = s
        best = max(scores.values(), default=0)
        links[rec.doc_id] = sorted(d for d, s in scores.items() if s == best) if best >= 3 else []
    vals = {r.doc_id: {_value_tokens(c["value"]) for c in raw.get(r.doc_id, []) if c.get("value")} for r in records}
    for _ in range(2):
        for rec in records:
            if links[rec.doc_id]:
                continue
            for other in records:
                if other.doc_id == rec.doc_id or not links[other.doc_id]:
                    continue
                if any(len(a) >= 3 and (a <= b or b <= a) for a in vals[rec.doc_id] for b in vals[other.doc_id] if b):
                    links[rec.doc_id] = list(links[other.doc_id])
                    break
    return links


# ---------------------------------------------------------------- claims with time and edges

def _epoch(iso: Optional[str]) -> Optional[int]:
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None
        return int(dt.timestamp())
    except ValueError:
        return None


def build_claims(records: list[SourceRecord], raw: dict[str, list[dict]], links: dict[str, list[str]]) -> list[Claim]:
    out: list[Claim] = []
    for rec in records:
        for i, c in enumerate(raw.get(rec.doc_id, [])):
            eff = _epoch(c.get("effective_time"))
            ref = _epoch(c.get("refers_to_time"))
            valid_from = eff if eff is not None else (ref if ref is not None and c["status"] in ("provisional", "secondary_report") else rec.published_epoch)
            out.append(Claim(
                claim_id=f"{rec.doc_id}#{i}", source_doc=rec.doc_id, event_docs=list(links.get(rec.doc_id, [])),
                subject=c.get("subject") or "", attribute=c["attribute"], value=c.get("value"),
                population=c.get("population"), status=c["status"], basis=c["basis"], authority=rec.authority,
                published_epoch=rec.published_epoch, valid_from_epoch=valid_from, refers_to_epoch=ref,
                quote=c.get("quote") or ""))
    _add_edges(out)
    return out


def _family(attr: str) -> str:
    return FAMILY.get(attr, attr)


def _vals(v: Optional[str]) -> set[str]:
    return {fold(x).split(" (")[0].strip() for x in (v or "").split(";") if x.strip()}


COMPARABLE = {"rank_1", "rank_2", "rank_3", "rank_4", "venue", "start_time", "finish_time", "split_time",
              "competitors_started", "registered_entries", "nations", "badge_scans", "olympic_noc_credit",
              "sporting_nationality", "equipment_status", "start_permission", "penalty", "stoppage_duration"}
WEAK_STATUS = {"secondary_report", "projection", "unverified", "inquiry_opened"}


def _add_edges(claims: list[Claim]) -> None:
    """Only between claims on the same event and a comparable attribute family:
    DERIVED_FROM: a later claim from a strictly weaker document (or an equally weak derived/commentary one) that
      repeats an earlier claim's value is a copy of the earliest such claim. Copies are not extra witnesses.
    SUPERSEDES: a later claim from a strictly stronger document (tier 1-2, not itself a report/projection)
      whose value differs overrides the earlier claim."""
    groups: dict[tuple[str, str], list[Claim]] = defaultdict(list)
    for c in claims:
        fam = _family(c.attribute)
        if fam not in COMPARABLE:
            continue
        for ev in c.event_docs or ["-"]:
            groups[(ev, fam)].append(c)
    for cs in groups.values():
        # all values each document asserts for this family: a document listing two bronzes does not contradict
        # one listing one of them; it is a superset.
        doc_vals: dict[str, set[str]] = defaultdict(set)
        for c in cs:
            doc_vals[c.source_doc] |= _vals(c.value)
        cs = sorted(cs, key=lambda c: (c.published_epoch, c.claim_id))
        for i, c in enumerate(cs):
            for prev in cs[:i]:
                if prev.source_doc == c.source_doc:
                    continue
                cv, pv = _vals(c.value), _vals(prev.value)
                weaker = c.authority > prev.authority or (c.authority == prev.authority and c.authority >= 4)
                if cv and cv <= doc_vals[prev.source_doc] and weaker and not c.derived_from:
                    c.derived_from.append(prev.claim_id)
                if (c.authority <= 2 and c.authority < prev.authority and c.status not in WEAK_STATUS and pv
                        and not pv <= doc_vals[c.source_doc] and prev.claim_id not in c.supersedes):
                    c.supersedes.append(prev.claim_id)
