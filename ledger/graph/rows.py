"""Row shapes shared by both stores, and conversion from parsed records. Both stores return exactly these dicts,
so tools and tests do not care which store answered."""
from __future__ import annotations

import json

from ledger.model import Claim, Event, Film, Mention, OfficeTerm, SourceRecord
from ledger.text import fold, name_key


def event_row(e: Event) -> dict:
    return {
        "doc": e.doc_id, "title": e.title, "sport": e.sport, "event": e.event_name, "year": e.year,
        "season": e.season, "games": e.games, "series": e.series_key, "venue": e.venue, "date": e.date_text,
        "competitors": e.competitors, "competitors_raw": e.competitors_raw, "nations": e.nations,
        "is_team": e.is_team, "kind": e.kind, "prev_year": e.prev_year, "next_year": e.next_year,
        "synthetic": e.synthetic,
        "medals": [{"colour": m.colour, "slot": m.slot, "athlete": m.athlete, "noc": m.noc, "team": m.team}
                   for m in e.medals],
    }


def medals_json(e: Event) -> str:
    return json.dumps(event_row(e)["medals"], ensure_ascii=False)


def film_row(f: Film) -> dict:
    def money(m):
        return None if m is None else {"low": m.low, "high": m.high, "currency": m.currency, "raw": m.raw}
    return {"doc": f.doc_id, "title": f.title, "year": f.year, "directors": f.directors,
            "budget": money(f.budget), "gross": money(f.gross),
            "gross_to_budget": None if f.gross_to_budget is None else round(f.gross_to_budget, 4)}


def term_row(t: OfficeTerm) -> dict:
    return {"term": t.term_id, "person": t.person, "doc": t.person_doc, "office": t.office, "office_raw": t.office_raw,
            "index": t.index, "start": t.start, "end": t.end, "start_iso": t.start_iso, "end_iso": t.end_iso,
            "days": t.days, "predecessor": t.predecessor, "successor": t.successor}


def mention_row(m: Mention) -> dict:
    return {"doc": m.doc_id, "section": m.section, "item": m.item, "year": m.year, "detail": m.detail}


def claim_row(c: Claim, src: SourceRecord) -> dict:
    return {"claim": c.claim_id, "doc": c.source_doc, "events": c.event_docs, "subject": c.subject,
            "attribute": c.attribute, "value": c.value, "population": c.population, "status": c.status,
            "basis": c.basis, "authority": c.authority, "source": src.descriptor, "source_title": src.title,
            "published": src.published_iso, "published_epoch": c.published_epoch,
            "valid_from_epoch": c.valid_from_epoch, "refers_to_epoch": c.refers_to_epoch, "quote": c.quote,
            "supersedes": c.supersedes, "derived_from": c.derived_from}


def keys_for_name(name: str) -> str:
    return name_key(name)


def folded(s: str) -> str:
    return fold(s)
