"""Parse the whole corpus into the typed collections that become the graph (GraphData)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ledger.model import Chunk, Doc, Event, Film, Mention, OfficeTerm, SourceRecord
from ledger.parse.chunk import chunks_of
from ledger.parse.film import film_from_doc
from ledger.parse.infobox import first_kind
from ledger.parse.mentions import mentions_from_doc
from ledger.parse.office import terms_from_doc
from ledger.parse.olympic import event_from_doc
from ledger.parse.source import source_from_doc
from ledger.text import strip_disambiguator

PERSON_KINDS = ("infobox person", "infobox officeholder", "infobox writer", "infobox scientist")


@dataclass
class GraphData:
    docs: dict[str, Doc]
    events: list[Event] = field(default_factory=list)
    films: list[Film] = field(default_factory=list)
    terms: list[OfficeTerm] = field(default_factory=list)
    mentions: list[Mention] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    persons: dict[str, str] = field(default_factory=dict)   # person name -> doc_id
    chunks: list[Chunk] = field(default_factory=list)
    kinds: dict[str, str] = field(default_factory=dict)     # doc_id -> document kind

    @property
    def games(self) -> list[tuple[int, str]]:
        return sorted({(e.year, e.season) for e in self.events})


def doc_kind(doc: Doc) -> str:
    if doc.doc_id.startswith("SYN-LA28-S") or (doc.synthetic and "\nSource:" in doc.text[:600]):
        return "source_record"
    k = first_kind(doc.text) or ""
    if re.search(r"at the \d{4} (Summer|Winter) Olympics", doc.title):
        return "olympic_event"
    if k == "infobox film":
        return "film"
    if k == "infobox officeholder":
        return "officeholder"
    if k in PERSON_KINDS or not k:
        return "person"
    return k.replace("infobox ", "") or "other"


def parse_corpus(docs: list[Doc], with_chunks: bool = True) -> GraphData:
    g = GraphData(docs={d.doc_id: d for d in docs})
    for d in docs:
        kind = doc_kind(d)
        g.kinds[d.doc_id] = kind
        if kind == "source_record":
            s = source_from_doc(d)
            if s:
                g.sources.append(s)
        elif kind == "olympic_event":
            e = event_from_doc(d)
            if e:
                g.events.append(e)
        elif kind == "film":
            f = film_from_doc(d)
            if f:
                g.films.append(f)
        elif kind == "officeholder":
            g.terms.extend(terms_from_doc(d))
            g.persons[strip_disambiguator(d.title)] = d.doc_id
        elif kind == "person":
            g.persons[strip_disambiguator(d.title)] = d.doc_id
        if kind != "source_record":
            g.mentions.extend(mentions_from_doc(d))
        if with_chunks:
            g.chunks.extend(chunks_of(d))
    return g
