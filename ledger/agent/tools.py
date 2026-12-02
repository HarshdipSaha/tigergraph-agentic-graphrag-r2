"""Agent tools. Each tool grounds its slots against graph catalogs, runs installed queries, and returns a ToolOutput
with structured data, citations, coverage and named problems. Tools never answer from model knowledge.

Problem codes drive the agent's next step (one replan, or a disambiguation call):
  no_games, no_sport, no_event, no_athlete, no_person, no_film, no_text, ambiguous_* (resolved inside the tool by a
  disambiguation call), missing_years (some requested editions absent -> partial).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ledger.agent.ground import Match, match_events, match_name, match_sport, resolve_games
from ledger.agent.resolver import resolve_claims
from ledger.embed import embed
from ledger.text import fold, name_key

COLOURS = ("gold", "silver", "bronze")


@dataclass
class ToolOutput:
    tool: str
    args: dict
    status: str                    # ok | partial | not_found
    data: dict = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    problems: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)   # passages / claims for compose
    certificate: dict = field(default_factory=dict)      # structural_bound vs evidence_set_size


class Ctx:
    """Per-question context: the traced store, the LLM (for disambiguation), and the step recorder."""

    def __init__(self, db, llm, question: str, record_llm: Callable[[str, Any], None],
                 catalog: Optional[dict] = None):
        self.db, self.llm, self.question, self.record_llm = db, llm, question, record_llm
        self._games: Optional[list[dict]] = (catalog or {}).get("games")      # read once per run (Agent.warm)
        self._sports: Optional[list[dict]] = (catalog or {}).get("sports")

    def games(self) -> list[dict]:
        if self._games is None:
            self._games = self.db.games_list()
        return self._games

    def sports(self) -> list[dict]:
        if self._sports is None:
            self._sports = self.db.sport_list()
        return self._sports

    def disambiguate(self, slot: str, value: str, options: list[str]) -> Optional[int]:
        from ledger.agent.planner import disambiguate
        return disambiguate(self, slot, value, options)


# ---------------------------------------------------------------------------------------------------- grounding

def _sport(ctx: Ctx, sport: Optional[str]) -> tuple[Optional[dict], Optional[dict]]:
    if not sport:
        return None, None
    m = match_sport(sport, ctx.sports())
    if m.verdict == "unique":
        return next(s for s in ctx.sports() if s["sport"] == m.best["name"]), None
    if m.verdict == "ambiguous":
        opts = [c["name"] for c in m.candidates]
        i = ctx.disambiguate("sport", sport, opts)
        if i is not None:
            return next(s for s in ctx.sports() if s["sport"] == opts[i]), None
    return None, {"code": "no_sport", "slot": sport, "known": [s["sport"] for s in ctx.sports()][:80]}


def _games(ctx: Ctx, year: Optional[int], season: Optional[str], sport_row: Optional[dict]) -> tuple[Optional[dict], Optional[dict]]:
    rows = resolve_games(year, season, ctx.games(), sport_row["seasons"] if sport_row else None)
    if len(rows) == 1:
        return rows[0], None
    if not rows:
        return None, {"code": "no_games", "slot": f"{year} {season or ''}".strip(),
                      "known": [g["games"] for g in ctx.games()]}
    opts = [g["games"] for g in rows]
    i = ctx.disambiguate("Games", f"{year}", opts)
    return (rows[i], None) if i is not None else (None, {"code": "no_games", "slot": str(year)})


def _series(ctx: Ctx, sport: Optional[str], event: Optional[str], season: Optional[str]) -> tuple[Optional[dict], list[dict], Optional[dict]]:
    """-> (series row, catalog, problem)."""
    sport_row, prob = _sport(ctx, sport)
    if prob and sport:
        return None, [], prob
    catalog = ctx.db.series_catalog(sport=sport_row["sport"] if sport_row else "", season=season or "")
    if not event:
        return None, catalog, {"code": "no_event", "slot": "", "known": [c["event"] for c in catalog][:60]}
    m: Match = match_events(event, catalog, sport_row["sport"] if sport_row else "")
    if m.verdict == "unique":
        return m.best, catalog, None
    if m.verdict == "ambiguous":
        opts = [f"{c['sport']} — {c['event']} ({c['season']}; editions {', '.join(map(str, c['years']))})" for c in m.candidates]
        i = ctx.disambiguate("event", event, opts)
        if i is not None:
            return m.candidates[i], catalog, None
    near = [f"{c['sport']} — {c['event']} ({c['season']})" for c in (m.candidates or [])[:6]]
    return None, catalog, {"code": "no_event", "slot": event, "nearest": near}


def _athlete(ctx: Ctx, name: Optional[str]) -> tuple[Optional[str], Optional[dict]]:
    if not name:
        return None, {"code": "no_athlete", "slot": ""}
    parts = name_key(name).split()
    rows = ctx.db.find_athletes(key=parts[-1] if parts else name)
    names = [r["athlete"] for r in rows]
    m = match_name(name, names)
    if m.verdict == "unique":
        return m.best["name"], None
    if m.verdict == "ambiguous":
        opts = [c["name"] for c in m.candidates]
        i = ctx.disambiguate("athlete", name, opts)
        if i is not None:
            return opts[i], None
    return None, {"code": "no_athlete", "slot": name, "nearest": names[:8]}


def _medal_names(row: dict, colour: str) -> list[str]:
    return [m["athlete"] for m in row["medals"] if m["colour"] == colour]


def _medal_nocs(row: dict, colour: str) -> list[str]:
    out = []
    for m in row["medals"]:
        if m["colour"] == colour and m["noc"] and m["noc"] not in out:
            out.append(m["noc"])
    return out


def _fmt_names(row: dict, colour: str) -> Any:
    names, nocs = _medal_names(row, colour), _medal_nocs(row, colour)
    if row["is_team"] and nocs:
        members = ", ".join(names)
        return f"{'/'.join(nocs)} ({members})" if names and names != nocs else "/".join(nocs)
    if len(names) == 1:
        return names[0]
    return names or None


def _empty(row: dict, fields: list[str]) -> bool:
    keys = [k for f in fields for k in (COLOURS if f == "medallists" else (f,))]
    return all(row.get(k) in (None, "", []) for k in keys)


# ---------------------------------------------------------------------------------------------------- tools

def event_results(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("event_results", a, "ok")
    series, _, prob = _series(ctx, a.get("sport"), a.get("event"), a.get("season"))
    if prob:
        out.status, out.problems = "not_found", [prob]
        return out
    rows = ctx.db.series_events(series=series["series"])
    by_year = {r["year"]: r for r in rows}
    requested: Optional[list[int]] = None
    if a.get("relative_to") and a.get("direction"):
        seasons = [g for g in ctx.games() if g["season"] == series["season"]]
        ref = a["relative_to"]
        cand = [g["year"] for g in seasons if (g["year"] > ref if a["direction"] == "next" else g["year"] < ref)]
        if not cand:
            out.status = "not_found"
            out.problems = [{"code": "no_games", "slot": f"{a['direction']} {series['season']} Games after {ref}"}]
            return out
        requested = [min(cand) if a["direction"] == "next" else max(cand)]
        out.notes.append(f"The {series['season']} Games {'after' if a['direction'] == 'next' else 'before'} {ref} in the corpus: {requested[0]}.")
    elif a.get("years"):
        requested = sorted(set(a["years"]))
    elif a.get("year"):
        requested = [a["year"]]
    lo, hi = a.get("year_from"), a.get("year_to")
    picked = [r for r in rows if (requested is None or r["year"] in requested)
              and (lo is None or r["year"] >= lo) and (hi is None or r["year"] <= hi)]
    fields = a.get("fields") or ["gold"]
    table = []
    for r in sorted(picked, key=lambda r: r["year"]):
        item: dict[str, Any] = {"year": r["year"], "doc": r["doc"]}
        for f in fields:
            if f in COLOURS:
                item[f] = _fmt_names(r, f)
                if r["is_team"] or a.get("with_nations"):
                    item[f + "_noc"] = "/".join(_medal_nocs(r, f))
            elif f == "medallists":
                for c in COLOURS:
                    item[c] = _fmt_names(r, c)
            elif f in ("nations", "competitors"):
                item[f] = r[f]
                if f == "competitors" and r["competitors_raw"] and r["competitors"] is not None and not r["competitors_raw"].strip().isdigit():
                    item["competitors_raw"] = r["competitors_raw"]
            elif f == "venue":
                item["venue"] = r["venue"] or None
            elif f == "date":
                item["date"] = r["date"] or None
        if r["is_team"]:
            item["team_event"] = True
        table.append(item)
    missing = sorted(set(requested) - {r["year"] for r in picked}) if requested else []
    out.data = {"event": series["event"], "sport": series["sport"], "season": series["season"], "fields": fields,
                "rows": table, "missing_years": missing, "editions_in_corpus": series["years"]}
    out.citations = [r["doc"] for r in table]
    for f in ("nations", "competitors"):
        if f in fields and len(table) > 1:
            have = [r for r in table if r.get(f) is not None]
            if have:
                out.data[f"max_{f}"] = max(have, key=lambda r: r[f])
                out.data[f"min_{f}"] = min(have, key=lambda r: r[f])
            if len(have) < len(table):
                out.notes.append(f"{len(table) - len(have)} edition(s) have no {f} value in their infobox and were not ranked.")
    out.certificate = {"structural_bound": len(rows) if requested is None else len(requested), "evidence_set_size": len(table)}
    if missing and table:
        out.status = "partial"
        out.problems.append({"code": "missing_years", "years": missing})
    elif table and all(_empty(r, fields) for r in table):
        # the infobox has none of the asked values: hand the article text to compose, which answers or abstains
        out.status = "no_value"
        out.notes.append(f"The infobox holds no {', '.join(fields)} value; read the article passages.")
        out.evidence = [{"kind": "passage", "doc": c["doc"], "title": c["title"], "section": c["section"], "text": c["text"]}
                        for c in ctx.db.doc_chunks(docs=out.citations[:3])]
    elif not table:
        out.status = "not_found"
        out.problems.append({"code": "missing_years" if requested else "no_rows", "years": missing,
                             "editions_in_corpus": series["years"]})
    return out


def sport_events(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("sport_events", a, "ok")
    sport_row, prob = _sport(ctx, a.get("sport"))
    games, gprob = _games(ctx, a.get("year"), a.get("season"), sport_row)
    if prob or gprob:
        out.status, out.problems = "not_found", [p for p in (prob, gprob) if p]
        return out
    rows = ctx.db.games_events(games=games["games"], sport=sport_row["sport"] if sport_row else "")
    colour = a.get("colour") or "gold"
    nation = (a.get("nation") or "").upper()
    table = []
    for r in rows:
        if nation:
            cols = COLOURS if colour == "any" else (colour,)
            hit = [c for c in cols for m in r["medals"] if m["colour"] == c and m["noc"].upper() == nation]
            if not hit:
                continue
            item = {"event": r["event"], "doc": r["doc"]}
            for c in dict.fromkeys(hit):
                item[c] = _fmt_names(r, c)
            table.append(item)
        else:
            table.append({"event": r["event"], "doc": r["doc"], "gold": _fmt_names(r, "gold"),
                          "nations": r["nations"], "competitors": r["competitors"]})
    table.sort(key=lambda r: r["event"])
    out.data = {"games": games["games"], "sport": sport_row["sport"] if sport_row else None, "nation": nation or None,
                "colour": colour, "rows": table, "events_scanned": len(rows)}
    out.citations = [r["doc"] for r in table]
    out.certificate = {"structural_bound": len(rows), "evidence_set_size": len(rows)}
    if not rows:
        out.status = "not_found"
        out.problems.append({"code": "no_rows", "slot": f"{a.get('sport')} at {games['games']}"})
    return out


def extreme_event(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("extreme_event", a, "ok")
    sport_row, prob = _sport(ctx, a.get("sport"))
    games, gprob = _games(ctx, a.get("year"), a.get("season"), sport_row)
    if prob or gprob:
        out.status, out.problems = "not_found", [p for p in (prob, gprob) if p]
        return out
    measure = a.get("measure") or "nations"
    order = a.get("order") or "max"
    rows = ctx.db.extreme_event(games=games["games"], sport=sport_row["sport"] if sport_row else "", measure=measure, order=order)
    scan = next(r for r in rows if r["kind"] == "scan")
    best = [r for r in rows if r["kind"] == "best"]
    out.data = {"games": games["games"], "sport": sport_row["sport"] if sport_row else None, "measure": measure,
                "order": order, "best": [{"event": b["event"], measure: b["value"], "doc": b["doc"]} for b in best],
                "events_scanned": scan["value"], "events_with_value": scan["with_value"]}
    out.citations = [b["doc"] for b in best]
    out.certificate = {"structural_bound": scan["value"], "evidence_set_size": scan["with_value"]}
    if scan["with_value"] < scan["value"]:
        out.notes.append(f"{scan['value'] - scan['with_value']} of {scan['value']} events have no {measure} value and were not ranked.")
    if not best:
        out.status = "not_found"
        out.problems.append({"code": "no_rows"})
    return out


def medal_table(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("medal_table", a, "ok")
    sport_row, prob = _sport(ctx, a.get("sport"))
    games, gprob = (None, None)
    if a.get("year"):
        games, gprob = _games(ctx, a.get("year"), a.get("season"), sport_row)
    if prob or gprob:
        out.status, out.problems = "not_found", [p for p in (prob, gprob) if p]
        return out
    colour = a.get("colour") or "gold"
    group = a.get("group_by") or "nation"
    rows = ctx.db.medal_tally(games=games["games"] if games else "", sport=sport_row["sport"] if sport_row else "",
                              colour=colour, individual_only=bool(a.get("individual_only")))
    scanned = next(r["medals"] for r in rows if r["kind"] == "scan")
    kind = "noc" if group == "nation" else "athlete"
    groups = sorted((r for r in rows if r["kind"] == kind), key=lambda r: (-r["medals"], r["key"]))
    unit = {"gold": "golds", "silver": "silvers", "bronze": "bronzes"}.get(colour, "medals")
    key = "noc" if group == "nation" else "athlete"
    mode = a.get("output") or "top"
    if mode == "top" and groups:
        top = [g for g in groups if g["medals"] == groups[0]["medals"]]
        sel = top
    elif mode == "at_least":
        sel = [g for g in groups if g["medals"] >= (a.get("min_count") or 2)]
    else:
        sel = groups
    table = []
    for g in sel:
        item = {key: g["key"], unit: g["medals"], "events": g["events"]}
        if key == "athlete":
            item["noc"] = g["noc"]
        table.append(item)
    out.data = {"games": games["games"] if games else "all", "sport": sport_row["sport"] if sport_row else "all sports",
                "colour": colour, "group_by": group, "mode": mode, "unit": unit, "rows": table,
                "groups_total": len(groups), "events_scanned": scanned}
    out.citations = sorted({d for g in sel for d in g["docs"]})
    out.certificate = {"structural_bound": scanned, "evidence_set_size": scanned}
    if not scanned:
        out.status = "not_found"
        out.problems.append({"code": "no_rows"})
    return out


def repeat_winners(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("repeat_winners", a, "ok")
    sport_row, prob = _sport(ctx, a.get("sport"))
    if prob:
        out.status, out.problems = "not_found", [prob]
        return out
    rows = ctx.db.repeat_winners(sport=sport_row["sport"] if sport_row else "", season=a.get("season") or "",
                                 colour=a.get("colour") or "gold", min_games=a.get("min_games") or 2,
                                 individual_only=bool(a.get("individual_only")))
    scan = next(r for r in rows if r["kind"] == "scan")
    win = sorted((r for r in rows if r["kind"] == "winner"), key=lambda r: (r["athlete"], r["event"]))
    out.data = {"sport": sport_row["sport"] if sport_row else "all", "rows": [
        {"athlete": r["athlete"], "event": r["event"], "years": r["years"], "noc": r["noc"]} for r in win],
        "series_scanned": scan["series_scanned"]}
    out.citations = sorted({d for r in win for d in r["docs"]})
    out.certificate = {"structural_bound": scan["series_scanned"], "evidence_set_size": scan["series_scanned"]}
    return out


def athlete_medals(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("athlete_medals", a, "ok")
    name, prob = _athlete(ctx, a.get("athlete"))
    if prob:
        out.status, out.problems = "not_found", [prob]
        return out
    rows = ctx.db.athlete_medals(athletes=[name])
    colour = a.get("colour") or "any"
    sport = fold(a.get("sport") or "")
    scoped = [r for r in rows if (colour == "any" or r["colour"] == colour)
              and (not a.get("year") or r["year"] == a["year"]) and (not a.get("season") or r["season"] == a["season"])
              and (not sport or fold(r["sport"]).startswith(sport[:4]))]
    # An athlete's own medal = an infobox slot that names the athlete alone. Team entries (where the athlete is one
    # name inside a team's member list) are reported separately unless the question asks for them.
    include_team = bool(a.get("include_team"))
    sel = [r for r in scoped if include_team or not r["team"]]
    team = [r for r in scoped if r["team"]] if not include_team else []
    key = lambda r: (r["year"], r["event"], COLOURS.index(r["colour"]))
    sel.sort(key=key)
    team.sort(key=key)
    out.data = {"athlete": name, "rows": [{"year": r["year"], "event": r["event"], "sport": r["sport"],
                                           "medal": r["colour"], **({"team": True} if r["team"] else {})} for r in sel],
                "team_medals": [{"year": r["year"], "event": r["event"], "medal": r["colour"]} for r in team],
                "medals_total": len(rows)}
    out.citations = sorted({r["doc"] for r in sel})
    out.certificate = {"structural_bound": len(rows), "evidence_set_size": len(sel) + len(team)}
    if not sel and not team:
        out.status = "not_found" if not rows else "ok"
    return out


def films(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("films", a, "ok")
    rows: list[dict] = []
    if not a.get("director") and not a.get("title"):
        out.status, out.problems = "not_found", [{"code": "no_filter", "slot": "films needs a director or a title"}]
        return out
    if a.get("director"):
        rows = ctx.db.films_by_director(key=a["director"])
        if not rows:
            out.status, out.problems = "not_found", [{"code": "no_person", "slot": a["director"]}]
            return out
    if a.get("title"):
        trows = ctx.db.films_by_title(key=a["title"])
        rows = [r for r in rows if r in trows] if a.get("director") else trows
        if not trows:
            ments = ctx.db.find_mentions(key=a["title"])
            texts = ctx.db.find_text(phrase=a["title"], limit=8)
            out.status = "not_found"
            out.problems = [{"code": "no_film", "slot": a["title"],
                             "mentioned_in": sorted({m["doc"] for m in ments} | {t["doc"] for t in texts})}]
            out.evidence = _mention_evidence(ctx, ments, texts, a["title"])
            out.notes.append(f"No article for {a['title']!r}; it is only mentioned inside other articles (evidence). "
                             "A list item's section heading says what the list is: an item under 'Films directed by "
                             "X' was directed by X, whatever article the list sits in.")
            return out
    if a.get("released_before"):
        rows = [r for r in rows if r["year"] and r["year"] < a["released_before"]]
    if a.get("released_after"):
        rows = [r for r in rows if r["year"] and r["year"] > a["released_after"]]
    metric = a.get("metric")
    compared = [r["doc"] for r in rows] if metric and (a.get("op") or a.get("sort")) else []

    def val(r):
        if metric == "gross_to_budget":
            return r["gross_to_budget"]
        m = r.get(metric) if metric else None
        return None if not m else (m["low"] + m["high"]) / 2
    if metric and a.get("op") and a.get("value") is not None:
        op, v = a["op"], float(a["value"])
        rows = [r for r in rows if val(r) is not None and (val(r) < v if op == "lt" else val(r) > v)]
    if metric and a.get("sort"):
        have = [r for r in rows if val(r) is not None]
        rows = sorted(have, key=val, reverse=a["sort"] == "desc")
    if a.get("limit"):
        rows = rows[: a["limit"]]
    table = []
    for r in rows:
        item = {"film": r["title"], "year": r["year"]}
        if metric in ("budget", "gross_to_budget") or a.get("show_money"):
            item["budget"] = r["budget"]["raw"] if r["budget"] else None
        if metric in ("gross", "gross_to_budget") or a.get("show_money"):
            item["gross"] = r["gross"]["raw"] if r["gross"] else None
        if metric == "gross_to_budget":
            item["gross_to_budget"] = round(r["gross_to_budget"], 2) if r["gross_to_budget"] else None
        if a.get("title") and not metric:
            item["directors"] = r["directors"]
            item["budget"] = r["budget"]["raw"] if r["budget"] else None
            item["gross"] = r["gross"]["raw"] if r["gross"] else None
        item["doc"] = r["doc"]
        table.append(item)
    out.data = {"rows": table, "metric": metric}
    out.citations = list(dict.fromkeys([r["doc"] for r in table] + (compared if table else [])))
    if a.get("title") and table and metric in (None, "budget", "gross"):
        field_name = metric or None
        if field_name and table[0].get(field_name) is None:
            out.status = "not_found"
            out.problems.append({"code": "no_value", "slot": field_name})
    return out


def office_terms(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("office_terms", a, "ok")
    person, office = a.get("person") or "", a.get("office") or ""
    rows = ctx.db.office_terms(person=person, office=office) if person else ctx.db.office_terms(person="", office=office)
    if not rows and person and office:
        rows = ctx.db.office_terms(person=person, office="")
    if not rows:
        out.status, out.problems = "not_found", [{"code": "no_person", "slot": person or office}]
        return out
    chain = list(rows)
    follow = a.get("follow")
    depth = min(int(a.get("depth") or 1), 3)
    if follow:
        dirs = ("predecessor", "successor") if follow == "both" else (follow,)
        for d in dirs:
            frontier = [r for r in rows if not office or fold(office) in fold(r["office"]) or fold(office) in fold(r["office_raw"])] or rows
            for _ in range(depth):
                nxt = []
                for r in frontier:
                    nm = r.get(d)
                    if not nm:
                        continue
                    more = ctx.db.office_terms(person=nm, office=r["office"])
                    if more:
                        for m in more:
                            if m not in chain:
                                chain.append(m)
                        nxt.extend(more)
                    else:
                        out.notes.append(f"{nm} ({d} of {r['person']} as {r['office']}) has no officeholder article in the corpus.")
                frontier = nxt
    table = []
    for r in chain:
        years = round(r["days"] / 365.25, 2) if r["days"] else None
        table.append({"person": r["person"], "office": r["office_raw"] or r["office"], "start": r["start"], "end": r["end"] or None,
                      "length_years": years, "length_days": r["days"], "predecessor": r["predecessor"] or None,
                      "successor": r["successor"] or None, "doc": r["doc"]})
    out.data = {"rows": table}
    out.citations = sorted({r["doc"] for r in table})
    out.evidence = [{"kind": "office_term", **r} for r in table]
    return out


def _mention_evidence(ctx: Ctx, ments: list[dict], texts: list[dict], name: str) -> list[dict]:
    """List items and literal passages that mention a name, each tagged with the title of the article it sits in,
    plus that article's lead passage (which says who or what the article is about)."""
    docs = list(dict.fromkeys([m["doc"] for m in ments] + [t["doc"] for t in texts]))[:4]
    leads: dict[str, dict] = {}
    if docs:
        for c in ctx.db.doc_chunks(docs=docs):
            if c["doc"] not in leads:
                leads[c["doc"]] = c
    ev: list[dict] = []
    for m in ments:
        ev.append({"kind": "list_item", "article_title": leads.get(m["doc"], {}).get("title"), **m})
    for t in texts:
        ev.append({"kind": "passage", "doc": t["doc"], "title": t["title"], "section": t["section"],
                   "text": _window(t["text"], name)})
    for d, c in leads.items():
        ev.append({"kind": "passage", "doc": d, "title": c["title"], "section": (c["section"] or "lead") + " (article lead)",
                   "text": c["text"][:500]})
    return ev


def hybrid_passages(ctx: Ctx, phrases: list[str], query: str = "", k: int = 6) -> list[dict]:
    """Hybrid retrieval inside TigerGraph: literal phrase hits (find_text) and nearest chunk vectors (chunk_search),
    fused by reciprocal rank. Used when no structured subject could be grounded."""
    lists: list[list[dict]] = []
    for ph in [p for p in dict.fromkeys(phrases) if p and len(p.strip()) >= 3][:2]:
        lists.append([dict(h, _phrase=ph) for h in ctx.db.find_text(phrase=ph, limit=20)])
    qv = embed([ctx.question + (" " + query if query else "")])[0]
    lists.append(ctx.db.chunk_search(vector=[float(x) for x in qv], k=8))
    score: dict[str, float] = {}
    keep: dict[str, dict] = {}
    for lst in lists:
        for rank, c in enumerate(lst):
            cid = c.get("chunk") or f"{c['doc']}#{c.get('section')}"
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + rank)
            keep.setdefault(cid, c)
    top = sorted(score, key=lambda c: -score[c])[:k]
    return [{"kind": "passage", "doc": keep[c]["doc"], "title": keep[c]["title"], "section": keep[c]["section"],
             "text": _window(keep[c]["text"], keep[c]["_phrase"], 700) if keep[c].get("_phrase") else keep[c]["text"][:700]}
            for c in top]


def text_search(ctx: Ctx, a: dict) -> ToolOutput:
    """Fallback (not offered to the planner): hybrid passages for subjects the structured tools could not ground."""
    out = ToolOutput("text_search", a, "ok")
    out.evidence = hybrid_passages(ctx, a.get("phrases") or [], a.get("query") or "")
    out.citations = sorted({e["doc"] for e in out.evidence})
    out.data = {"passages": len(out.evidence), "phrases": a.get("phrases") or []}
    out.notes.append("Passages from a hybrid literal + vector search: they may or may not be about the subject.")
    if not out.evidence:
        out.status = "not_found"
        out.problems.append({"code": "no_text", "slot": ", ".join(a.get("phrases") or [])})
    return out


def mentions(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("mentions", a, "ok")
    name = a.get("name") or ""
    ments = ctx.db.find_mentions(key=name)
    texts = ctx.db.find_text(phrase=name, limit=12)
    out.evidence = _mention_evidence(ctx, ments, texts, name)
    out.citations = sorted({e["doc"] for e in out.evidence})
    out.data = {"name": name, "list_items": len(ments), "passages": len(texts)}
    if not out.evidence:
        out.status = "not_found"
        out.problems.append({"code": "no_text", "slot": name})
    return out


def _window(text: str, name: str, width: int = 420) -> str:
    i = fold(text).find(fold(name))
    if i < 0 or len(text) <= width:
        return text[:width]
    s = max(0, i - width // 2)
    return text[s:s + width]


def read_text(ctx: Ctx, a: dict) -> ToolOutput:
    out = ToolOutput("read_text", a, "ok")
    docs: list[str] = []
    st = a.get("subject_type") or "event"
    if st == "event" and a.get("event"):
        series, _, prob = _series(ctx, a.get("sport"), a.get("event"), a.get("season"))
        if series:
            rows = ctx.db.series_events(series=series["series"])
            want = a.get("year")
            docs = [r["doc"] for r in rows if want is None or r["year"] == want]
            if want is not None and not docs:
                # The asked edition has no article; facts about it may live in other editions' articles
                # (indirect evidence). Read the whole series and let passage similarity pick.
                docs = [r["doc"] for r in rows]
                out.notes.append(f"No article for the {want} edition; searched the articles of every edition "
                                 f"({', '.join(map(str, series['years']))}).")
        elif prob:
            out.problems.append(prob)
    if st == "film" and a.get("name"):
        docs = [r["doc"] for r in ctx.db.films_by_title(key=a["name"])]
    if a.get("name") and st != "film":
        hits = ctx.db.find_text(phrase=a["name"], limit=30)
        counts: dict[str, int] = {}
        for h in hits:
            counts[h["doc"]] = counts.get(h["doc"], 0) + 1
        docs = list(dict.fromkeys(docs + sorted(counts, key=lambda d: -counts[d])[:3]))
    query = a.get("query") or ctx.question
    qv = embed([ctx.question + " " + query])[0]
    if docs:
        chunks = ctx.db.doc_chunks(docs=docs)
    else:
        out.evidence = hybrid_passages(ctx, [a.get("name") or "", a.get("event") or ""], query)
        out.citations = sorted({e["doc"] for e in out.evidence})
        out.data = {"docs": [], "passages": len(out.evidence)}
        out.notes.append("No subject could be grounded; passages come from a hybrid literal + vector search.")
        if not out.evidence:
            out.status = "not_found"
            out.problems.append({"code": "no_text", "slot": a.get("name") or a.get("event") or ""})
        return out
    if not chunks:
        out.status = "not_found"
        out.problems.append({"code": "no_text", "slot": a.get("name") or a.get("event") or ""})
        return out
    vecs = embed([c["section"] + ". " + c["text"] for c in chunks])
    sims = vecs @ qv
    order = list(np.argsort(-sims))
    k = len(chunks) if sum(len(c["text"].split()) for c in chunks) <= 650 else 5
    chosen = sorted(order[:k], key=lambda i: (chunks[i]["doc"], chunks[i].get("ordinal", 0)))
    out.evidence = [{"kind": "passage", "doc": chunks[i]["doc"], "title": chunks[i]["title"],
                     "section": chunks[i]["section"], "text": chunks[i]["text"]} for i in chosen]
    out.citations = sorted({e["doc"] for e in out.evidence})
    out.data = {"docs": docs, "passages": len(out.evidence)}
    return out


def source_claims(ctx: Ctx, a: dict) -> ToolOutput:
    named = {int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", ctx.question)}
    if a.get("event") and named and 2028 not in named and not re.search(r"\bLA\b|Los Angeles", ctx.question):
        a = {**a, "year": a["year"] if a.get("year") in named else max(named)}   # the question names another Games
    if a.get("year") and a["year"] != 2028 and a.get("event"):
        # source records exist only for 2028: an earlier edition's facts are in its article
        return read_text(ctx, {"subject_type": "event", "sport": a.get("sport"), "event": a["event"], "year": a["year"],
                               "season": a.get("season"), "name": a.get("person"), "query": a.get("topic")})
    out = ToolOutput("source_claims", a, "ok")
    event_docs: list[str] = []
    article = None
    if a.get("event"):
        series, _, prob = _series(ctx, a.get("sport"), a.get("event"), a.get("season") or "Summer")
        if series:
            rows = ctx.db.series_events(series=series["series"])
            year = a.get("year") or 2028
            hit = [r for r in rows if r["year"] == year]
            if hit:
                article = hit[0]
                event_docs = [article["doc"]]
        elif prob:
            out.problems.append(prob)
    person = a.get("person") or ""
    rows = ctx.db.claims_for(events=event_docs, person=person) if (event_docs or person) else []
    if not rows and not article:
        # Nothing grounded by name: retrieve the source records most similar to the question, then follow their
        # event links in the graph (the records are short; all of them are candidates).
        recs = ctx.db.source_records()
        if recs:
            qv = embed([ctx.question + " " + (a.get("topic") or "")])[0]
            sims = embed([r["title"] + ". " + r["body"] for r in recs]) @ qv
            # numbers the question quotes (not years) seed the search too: a record stating them is about the subject
            nums = [n for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d])", ctx.question)
                    if not re.fullmatch(r"(?:18|19|20)\d\d", n)]
            if nums:
                hits = np.array([sum(1 for n in nums if re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", r["body"]))
                                 for r in recs], dtype=float)
                sims = sims + 0.05 * hits
            order = list(np.argsort(-sims))
            top = [recs[i] for i in order[:3] if sims[i] >= sims[order[0]] - 0.08]
            event_docs = sorted({e for r in top for e in r["events"]})
            out.notes.append("Subject found by similarity over source records: " + ", ".join(r["doc"] for r in top))
            rows = ctx.db.claims_for(events=event_docs, person="") if event_docs else []
            if event_docs and len(event_docs) == 1:
                hit = ctx.db.events_by_doc(docs=event_docs)
                article = hit[0] if hit else None
    if not rows and not article:
        out.status = "not_found"
        out.problems.append({"code": "no_claims", "slot": a.get("event") or person})
        return out
    linked = sorted({e for r in rows for e in r["events"]})
    if person and not a.get("event") and not article and len(linked) == 1:
        # claims found by person or similarity: pull every rival claim about the same events (ABOUT edges), so the
        # resolver and the citations see the whole slot, not only the documents that name the person
        seen = {r["claim"] for r in rows}
        more = [r for r in ctx.db.claims_for(events=linked, person="") if r["claim"] not in seen]
        if more:
            rows = rows + more
            out.notes.append(f"Expanded to all {len(rows)} claims about the same event(s) via their graph links.")
    if rows and not article:
        # Grounded by person only: the claims' own ABOUT edges name the event; attach its article when one event
        # clearly dominates (the article is the organisers' tier-2 record of the event).
        counts: dict[str, int] = {}
        for r in rows:
            for e in r["events"]:
                counts[e] = counts.get(e, 0) + 1
        if counts:
            top = sorted(counts.items(), key=lambda kv: -kv[1])
            if len(top) == 1 or top[0][1] > top[1][1]:
                hit = ctx.db.events_by_doc(docs=[top[0][0]])
                article = hit[0] if hit else None
                if article:
                    out.notes.append(f"Event inferred from the claims' graph links: {article['title']}.")
    summary = resolve_claims(rows, article, a.get("as_of"))
    out.data = {"event_doc": article["doc"] if article else None, "claims": len(rows), "summary": summary}
    out.evidence = summary["evidence"]
    if article:
        # the event article's own narrative (e.g. a reallocation or conditions section) is evidence too
        for c in ctx.db.doc_chunks(docs=[article["doc"]]):
            if c["section"] and c["section"] != "Results table":
                out.evidence.append({"kind": "passage", "doc": c["doc"], "title": c["title"], "section": c["section"],
                                     "text": c["text"]})
    out.citations = sorted({r["doc"] for r in rows} | ({article["doc"]} if article else set()))
    out.certificate = {"structural_bound": len(rows), "evidence_set_size": len(rows)}
    return out


TOOLS: dict[str, Callable[[Ctx, dict], ToolOutput]] = {
    "event_results": event_results, "sport_events": sport_events, "extreme_event": extreme_event,
    "medal_table": medal_table, "repeat_winners": repeat_winners, "athlete_medals": athlete_medals,
    "films": films, "office_terms": office_terms, "mentions": mentions, "read_text": read_text,
    "source_claims": source_claims, "text_search": text_search,
}
STRUCTURED = {"event_results", "sport_events", "extreme_event", "medal_table", "repeat_winners", "athlete_medals", "films"}
