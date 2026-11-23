"""In-memory store with the same queries and row shapes as the installed GSQL queries (ledger/graph/queries.gsql).

Used by the offline test-suite and for development. Submission runs use the TigerGraph store; the trace marks every
step with `tigergraph: true|false`, so a memory run can never be passed off as a TigerGraph run.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from ledger.corpus import GraphData
from ledger.graph.rows import claim_row, event_row, film_row, mention_row, term_row
from ledger.model import Claim
from ledger.text import fold, name_key


class MemoryStore:
    is_tigergraph = False

    def __init__(self, g: GraphData, claims: list[Claim], chunk_vectors: Optional[np.ndarray] = None):
        self.g = g
        self.events = sorted(g.events, key=lambda e: (e.year, e.season, e.sport, e.event_name))
        self.by_doc = {e.doc_id: e for e in self.events}
        self.claims = claims
        self.sources = {s.doc_id: s for s in g.sources}
        self.chunks = g.chunks
        self.vectors = chunk_vectors
        self.chunk_fold = None

    def run(self, query: str, params: dict) -> tuple[list[dict], dict]:
        return getattr(self, "q_" + query)(**params), {}

    # ------------------------------------------------------------------ catalogs
    def q_games_list(self) -> list[dict]:
        c = defaultdict(int)
        for e in self.events:
            c[(e.year, e.season)] += 1
        return [{"games": f"{y} {s}", "year": y, "season": s, "events": n} for (y, s), n in sorted(c.items())]

    def q_sport_list(self) -> list[dict]:
        seasons, n = defaultdict(set), defaultdict(int)
        for e in self.events:
            seasons[e.sport].add(e.season)
            n[e.sport] += 1
        return [{"sport": s, "seasons": sorted(seasons[s]), "events": n[s]} for s in sorted(seasons)]

    def q_series_catalog(self, sport: str = "", season: str = "") -> list[dict]:
        years, rep = defaultdict(set), {}
        for e in self.events:
            if sport and fold(e.sport) != fold(sport):
                continue
            if season and e.season != season:
                continue
            years[e.series_key].add(e.year)
            rep[e.series_key] = e
        return [{"series": k, "sport": rep[k].sport, "event": rep[k].event_name, "season": rep[k].season,
                 "years": sorted(years[k])} for k in sorted(years)]

    # ------------------------------------------------------------------ events
    def q_series_events(self, series: str) -> list[dict]:
        return [event_row(e) for e in self.events if e.series_key == series]

    def q_games_events(self, games: str, sport: str = "") -> list[dict]:
        return [event_row(e) for e in self.events
                if e.games == games and (not sport or fold(e.sport) == fold(sport))]

    def q_events_by_doc(self, docs: list[str]) -> list[dict]:
        return [event_row(self.by_doc[d]) for d in docs if d in self.by_doc]

    def _scope(self, games: str, sport: str, season: str = ""):
        for e in self.events:
            if games and e.games != games:
                continue
            if season and e.season != season:
                continue
            if sport and fold(e.sport) != fold(sport):
                continue
            yield e

    def q_medal_tally(self, games: str, sport: str = "", colour: str = "gold", individual_only: bool = False) -> list[dict]:
        noc_events, ath_events, ath_noc = defaultdict(set), defaultdict(set), {}
        scanned = 0
        for e in self._scope(games, sport):
            if individual_only and e.is_team:
                continue
            scanned += 1
            for m in e.medals:
                if colour != "any" and m.colour != colour:
                    continue
                if m.noc:
                    noc_events[m.noc].add((e.doc_id, e.event_name))
                ath_events[m.athlete].add((e.doc_id, e.event_name))
                ath_noc[m.athlete] = m.noc
        rows = [{"kind": "scan", "key": "", "noc": "", "medals": scanned, "events": [], "docs": []}]
        for k, s in noc_events.items():
            rows.append({"kind": "noc", "key": k, "noc": k, "medals": len(s), "events": sorted(x[1] for x in s),
                         "docs": sorted(x[0] for x in s)})
        for k, s in ath_events.items():
            rows.append({"kind": "athlete", "key": k, "noc": ath_noc[k], "medals": len(s),
                         "events": sorted(x[1] for x in s), "docs": sorted(x[0] for x in s)})
        return rows

    def q_extreme_event(self, games: str, sport: str, measure: str, order: str) -> list[dict]:
        evs = list(self._scope(games, sport))
        have = [e for e in evs if getattr(e, measure) is not None]
        rows = [{"kind": "scan", "doc": "", "event": "", "value": len(evs), "with_value": len(have)}]
        if have:
            best = (min if order == "min" else max)(getattr(e, measure) for e in have)
            rows += [{"kind": "best", "doc": e.doc_id, "event": e.event_name, "value": best, "with_value": len(have)}
                     for e in have if getattr(e, measure) == best]
        return rows

    def q_repeat_winners(self, sport: str = "", season: str = "", colour: str = "gold", min_games: int = 2,
                         individual_only: bool = False) -> list[dict]:
        years, docs, label = defaultdict(set), defaultdict(set), {}
        series = set()
        for e in self._scope("", sport, season):
            if individual_only and e.is_team:
                continue
            series.add(e.series_key)
            for m in e.medals:
                if colour != "any" and m.colour != colour:
                    continue
                k = (m.athlete, e.series_key)
                years[k].add(e.year)
                docs[k].add(e.doc_id)
                label[k] = (e.sport, e.event_name, e.season, m.noc)
        rows = [{"kind": "scan", "athlete": "", "event": "", "sport": "", "season": "", "noc": "", "years": [],
                 "docs": [], "series_scanned": len(series)}]
        for k, ys in years.items():
            if len(ys) >= min_games:
                sp, ev, se, noc = label[k]
                rows.append({"kind": "winner", "athlete": k[0], "event": ev, "sport": sp, "season": se, "noc": noc,
                             "years": sorted(ys), "docs": sorted(docs[k]), "series_scanned": len(series)})
        return rows

    # ------------------------------------------------------------------ people
    def q_find_athletes(self, key: str) -> list[dict]:
        k = name_key(key)
        counts: dict[str, int] = defaultdict(int)
        for e in self.events:
            seen = set()
            for m in e.medals:
                if k and k in name_key(m.athlete) and m.athlete not in seen:
                    counts[m.athlete] += 1
                    seen.add(m.athlete)
            for r in e.results:
                if k and k in name_key(r.athlete) and r.athlete not in seen:
                    counts[r.athlete] += 1
                    seen.add(r.athlete)
        return [{"athlete": a, "events": 0} for a in sorted(counts)]   # same row shape as the installed query

    def q_athlete_medals(self, athletes: list[str]) -> list[dict]:
        want = {name_key(a) for a in athletes}
        rows = []
        for e in self.events:
            for m in e.medals:
                if name_key(m.athlete) in want:
                    rows.append({"athlete": m.athlete, "doc": e.doc_id, "sport": e.sport, "event": e.event_name,
                                 "year": e.year, "season": e.season, "colour": m.colour, "noc": m.noc,
                                 "team": m.team or e.is_team})
        return rows

    def q_films_by_director(self, key: str) -> list[dict]:
        k = name_key(key)
        return [film_row(f) for f in self.g.films if any(k == name_key(d) or (k and k in name_key(d)) for d in f.directors)]

    def q_films_by_title(self, key: str) -> list[dict]:
        k = name_key(key)
        return [film_row(f) for f in self.g.films if k and (k == name_key(f.title) or k == name_key(self.g.docs[f.doc_id].title))]

    def q_office_terms(self, person: str = "", office: str = "") -> list[dict]:
        pk, ok = name_key(person), name_key(office)
        return [term_row(t) for t in self.g.terms
                if (not pk or pk == name_key(t.person) or pk in name_key(t.person))
                and (not ok or ok in name_key(t.office) or ok in name_key(t.office_raw))]

    # ------------------------------------------------------------------ text
    def q_find_mentions(self, key: str) -> list[dict]:
        k = name_key(key)
        return [mention_row(m) for m in self.g.mentions if k and k == name_key(m.item)]

    def q_find_text(self, phrase: str, limit: int = 40) -> list[dict]:
        if self.chunk_fold is None:
            self.chunk_fold = [fold(c.text) for c in self.chunks]
        p = fold(phrase)
        out = []
        for c, t in zip(self.chunks, self.chunk_fold):
            if p and p in t:
                out.append({"chunk": c.chunk_id, "doc": c.doc_id, "title": self.g.docs[c.doc_id].title,
                            "section": c.section, "text": c.text})
                if len(out) >= limit:
                    break
        return out

    def q_doc_chunks(self, docs: list[str]) -> list[dict]:
        want = set(docs)
        return [{"chunk": c.chunk_id, "doc": c.doc_id, "title": self.g.docs[c.doc_id].title, "section": c.section,
                 "ordinal": c.ordinal, "text": c.text} for c in self.chunks if c.doc_id in want]

    def q_chunk_search(self, vector: list[float], k: int = 8) -> list[dict]:
        if self.vectors is None:
            return []
        v = np.asarray(vector, dtype=np.float32)
        sims = self.vectors @ v
        idx = np.argsort(-sims)[:k]
        return [{"chunk": self.chunks[i].chunk_id, "doc": self.chunks[i].doc_id,
                 "title": self.g.docs[self.chunks[i].doc_id].title, "section": self.chunks[i].section,
                 "text": self.chunks[i].text, "score": float(sims[i])} for i in idx]

    # ------------------------------------------------------------------ claims
    def q_source_records(self) -> list[dict]:
        links: dict[str, set[str]] = defaultdict(set)
        for c in self.claims:
            links[c.source_doc] |= set(c.event_docs)
        return [{"doc": s.doc_id, "title": s.title, "source": s.descriptor, "authority": s.authority,
                 "published": s.published_iso, "body": s.body, "events": sorted(links[s.doc_id])}
                for s in self.g.sources]

    def q_claims_for(self, events: list[str], person: str = "") -> list[dict]:
        want = set(events)
        pk = fold(person) if person else ""
        rows = []
        for c in self.claims:
            hit = bool(want & set(c.event_docs))
            if not hit and pk:
                hit = pk in fold(c.subject) or pk in fold(c.value or "") or pk in fold(c.quote)
                if not hit:
                    src = self.sources[c.source_doc]
                    hit = pk in fold(src.title + " " + src.body)
            if hit:
                rows.append(claim_row(c, self.sources[c.source_doc]))
        return rows
