"""Load parsed records, claims and chunk vectors into TigerGraph (graph LedgerR2) with batched upserts."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

from ledger.corpus import GraphData
from ledger.graph.rows import medals_json
from ledger.model import Claim
from ledger.text import fold, name_key, person_keys

BATCH = 400


def _i(v: Optional[int]) -> int:
    return -1 if v is None else int(v)


def _f(v: Optional[float]) -> float:
    return -1.0 if v is None else float(v)


def _chunks(xs: list, n: int = BATCH) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _upsert_v(conn, vtype: str, rows: list[tuple[str, dict]], log) -> None:
    for b in _chunks(rows):
        conn.upsertVertices(vtype, b)
    log(f"  {vtype}: {len(rows)}")


def _upsert_e(conn, src: str, etype: str, dst: str, rows: list[tuple[str, str, dict]], log) -> None:
    for b in _chunks(rows, 1000):
        conn.upsertEdges(src, etype, dst, b)
    log(f"  {etype}: {len(rows)}")


def load_all(conn, g: GraphData, claims: list[Claim], vectors: Optional[np.ndarray], log=print) -> None:
    docs = g.docs
    _upsert_v(conn, "Document", [(d.doc_id, {"title": d.title, "kind": g.kinds.get(d.doc_id, ""), "synthetic": d.synthetic,
                                              "approx_tokens": d.approx_tokens}) for d in docs.values()], log)
    ev = g.events
    _upsert_v(conn, "Games", [(f"{y} {s}", {"year": y, "season": s}) for y, s in sorted({(e.year, e.season) for e in ev})], log)
    _upsert_v(conn, "Sport", [(s, {"name_fold": fold(s)}) for s in sorted({e.sport for e in ev})], log)
    _upsert_v(conn, "Series", [(e.series_key, {"sport": e.sport, "event_name": e.event_name, "season": e.season})
                               for e in {e.series_key: e for e in ev}.values()], log)
    _upsert_v(conn, "Venue", [(v, {}) for v in sorted({e.venue for e in ev if e.venue})], log)
    _upsert_v(conn, "Event", [(e.doc_id, {
        "title": e.title, "sport": e.sport, "sport_fold": fold(e.sport), "event_name": e.event_name, "year": e.year,
        "season": e.season, "games": e.games, "series_key": e.series_key, "venue": e.venue, "date_text": e.date_text,
        "competitors": _i(e.competitors), "competitors_raw": e.competitors_raw, "nations": _i(e.nations),
        "is_team": e.is_team, "kind": e.kind, "prev_year": _i(e.prev_year), "next_year": _i(e.next_year),
        "synthetic": e.synthetic, "medals_json": medals_json(e)}) for e in ev], log)
    athletes = sorted({m.athlete for e in ev for m in e.medals} | {r.athlete for e in ev for r in e.results if r.athlete})
    _upsert_v(conn, "Athlete", [(a, {"name_key": name_key(a)}) for a in athletes], log)
    _upsert_e(conn, "Event", "PART_OF", "Games", [(e.doc_id, e.games, {}) for e in ev], log)
    _upsert_e(conn, "Event", "IN_SPORT", "Sport", [(e.doc_id, e.sport, {}) for e in ev], log)
    _upsert_e(conn, "Event", "OF_SERIES", "Series", [(e.doc_id, e.series_key, {}) for e in ev], log)
    _upsert_e(conn, "Event", "HELD_AT", "Venue", [(e.doc_id, e.venue, {}) for e in ev if e.venue], log)
    _upsert_e(conn, "Event", "DESCRIBED_BY", "Document", [(e.doc_id, e.doc_id, {}) for e in ev], log)
    _upsert_e(conn, "Event", "MEDAL", "Athlete", [(e.doc_id, m.athlete, {"colour": m.colour, "slot": m.slot, "noc": m.noc,
                                                                         "team": m.team}) for e in ev for m in e.medals], log)
    _upsert_e(conn, "Event", "RESULT", "Athlete", [(e.doc_id, r.athlete, {"rank_text": r.rank, "noc": r.noc, "mark": r.mark,
                                                                           "flag": r.flag}) for e in ev for r in e.results if r.athlete], log)
    by_series = defaultdict(dict)
    for e in ev:
        by_series[e.series_key][e.year] = e.doc_id
    nxt = []
    for e in ev:
        if e.next_year and e.next_year in by_series[e.series_key]:
            nxt.append((e.doc_id, by_series[e.series_key][e.next_year], {}))
    _upsert_e(conn, "Event", "NEXT_EDITION", "Event", nxt, log)

    _upsert_v(conn, "Film", [(f.doc_id, {
        "title": f.title, "title_key": name_key(f.title), "doc_title_key": name_key(docs[f.doc_id].title), "year": _i(f.year),
        "directors": "|".join(f.directors), "director_keys": "|" + "|".join(name_key(d) for d in f.directors) + "|",
        "budget_low": _f(f.budget.low if f.budget else None), "budget_high": _f(f.budget.high if f.budget else None),
        "budget_ccy": f.budget.currency if f.budget else "", "budget_raw": f.budget.raw if f.budget else "",
        "gross_low": _f(f.gross.low if f.gross else None), "gross_high": _f(f.gross.high if f.gross else None),
        "gross_ccy": f.gross.currency if f.gross else "", "gross_raw": f.gross.raw if f.gross else "",
        "ratio": _f(round(f.gross_to_budget, 4) if f.gross_to_budget else None)}) for f in g.films], log)
    persons = dict(g.persons)
    for f in g.films:
        for d in f.directors:
            persons.setdefault(d, "")
    _upsert_v(conn, "Person", [(p, {"name_key": name_key(p), "doc_id": doc}) for p, doc in persons.items()], log)
    _upsert_e(conn, "Film", "DIRECTED_BY", "Person", [(f.doc_id, d, {}) for f in g.films for d in f.directors], log)
    _upsert_v(conn, "OfficeTerm", [(t.term_id, {
        "person": t.person, "person_key": person_keys(t.person, t.alias), "doc_id": t.person_doc, "office": t.office,
        "office_key": name_key(t.office), "office_raw": t.office_raw, "idx": t.index, "term_start": t.start,
        "term_end": t.end, "start_iso": t.start_iso or "", "end_iso": t.end_iso or "", "days": _i(t.days),
        "predecessor": t.predecessor, "successor": t.successor}) for t in g.terms], log)
    _upsert_e(conn, "Person", "HELD", "OfficeTerm", [(t.person, t.term_id, {}) for t in g.terms if t.person in persons], log)
    works = {f"{m.item} ({m.year})": m for m in g.mentions}
    _upsert_v(conn, "Work", [(k, {"item": m.item, "item_key": name_key(m.item), "year": _i(m.year)}) for k, m in works.items()], log)
    _upsert_e(conn, "Document", "MENTIONS", "Work", [(m.doc_id, f"{m.item} ({m.year})", {"section": m.section, "detail": m.detail})
                                                     for m in g.mentions], log)

    src = {s.doc_id: s for s in g.sources}
    events_of = defaultdict(set)
    for c in claims:
        events_of[c.source_doc] |= set(c.event_docs)
    _upsert_v(conn, "SourceRecord", [(s.doc_id, {
        "title": s.title, "descriptor": s.descriptor, "authority": s.authority, "authority_label": s.authority_label,
        "published_iso": s.published_iso, "published_epoch": s.published_epoch, "body": s.body,
        "events_csv": ",".join(sorted(events_of[s.doc_id]))}) for s in g.sources], log)
    _upsert_v(conn, "Claim", [(c.claim_id, {
        "source_doc": c.source_doc, "source_descriptor": src[c.source_doc].descriptor, "source_title": src[c.source_doc].title,
        "published_iso": src[c.source_doc].published_iso, "events_csv": ",".join(c.event_docs), "subject": c.subject,
        "subject_fold": fold(c.subject), "attribute": c.attribute, "val": c.value or "", "val_fold": fold(c.value or ""),
        "population": c.population or "", "status": c.status, "basis": c.basis, "authority": c.authority,
        "published_epoch": c.published_epoch, "valid_from_epoch": _i(c.valid_from_epoch),
        "refers_to_epoch": _i(c.refers_to_epoch), "quote": c.quote, "quote_fold": fold(c.quote),
        "record_fold": fold(src[c.source_doc].title + " " + src[c.source_doc].body),
        "supersedes": ",".join(c.supersedes), "derived_from": ",".join(c.derived_from)}) for c in claims], log)
    _upsert_e(conn, "SourceRecord", "ASSERTS", "Claim", [(c.source_doc, c.claim_id, {}) for c in claims], log)
    _upsert_e(conn, "Claim", "ABOUT", "Event", [(c.claim_id, e, {}) for c in claims for e in c.event_docs], log)
    _upsert_e(conn, "Claim", "SUPERSEDES", "Claim", [(c.claim_id, s, {}) for c in claims for s in c.supersedes], log)
    _upsert_e(conn, "Claim", "DERIVED_FROM", "Claim", [(c.claim_id, s, {}) for c in claims for s in c.derived_from], log)

    rows = []
    for i, c in enumerate(g.chunks):
        attrs = {"doc_id": c.doc_id, "title": docs[c.doc_id].title, "ordinal": c.ordinal, "section": c.section,
                 "text": c.text, "text_fold": fold(c.text)}
        if vectors is not None:
            attrs["emb"] = [float(x) for x in vectors[i]]
        rows.append((c.chunk_id, attrs))
    for b in _chunks(rows, 200):
        conn.upsertVertices("Chunk", b)
    log(f"  Chunk: {len(rows)}")
    _upsert_e(conn, "Document", "HAS_CHUNK", "Chunk", [(c.doc_id, c.chunk_id, {}) for c in g.chunks], log)


def graph_counts(conn) -> dict:
    v = conn.getVertexCount("*")
    e = conn.getEdgeCount("*")
    return {"vertices": v, "edges": e, "vertices_total": sum(v.values()), "edges_total": sum(e.values())}


def json_dump(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
