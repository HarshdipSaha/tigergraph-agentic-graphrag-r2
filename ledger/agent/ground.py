"""Grounding: match a planner-filled slot (a sport, an event name, an athlete) against graph catalogs.

Grounding never looks at the question text; it compares a slot string with catalog rows returned by TigerGraph
queries. It returns ranked candidates and a verdict: `unique`, `ambiguous` (the disambiguation step then shows the
candidates to the model together with the question), or `none`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from rapidfuzz import fuzz

from ledger.text import fold, gender_of, name_key, numbers_in, tokens

STOP = {"the", "event", "events", "olympic", "olympics", "games", "final", "competition", "s", "of", "in", "at", "and",
        "a", "an", "s", "summer", "winter", "title", "tournament"}


@dataclass
class Match:
    verdict: str                         # unique | ambiguous | none
    best: Optional[dict] = None
    candidates: list[dict] = field(default_factory=list)   # [{..., "score": float}]


def _content(s: str, drop: set[str]) -> list[str]:
    return [t for t in tokens(s) if t not in STOP and t not in drop and t not in ("men", "women", "mixed")]


def event_score(query: str, cand: str, sport: str = "") -> float:
    """Score an event-name slot against a catalog event name. Gender and numbers must agree."""
    qg, cg = gender_of(query), gender_of(cand)
    if qg and cg and qg != cg:
        return 0.0
    drop = set(tokens(sport))
    qn, cn = numbers_in(query) - drop, numbers_in(cand)
    if qn and not qn <= cn:
        return 0.0
    q, c = _content(query, drop), _content(cand, drop)
    if not q:
        return 0.5 if not c else 0.2
    qs, cs = set(q), set(c)
    jac = len(qs & cs) / len(qs | cs) if qs | cs else 0.0
    cover = len(qs & cs) / len(cs) if cs else 0.0
    ratio = fuzz.token_set_ratio(" ".join(q), " ".join(c)) / 100.0
    score = 0.45 * jac + 0.25 * cover + 0.30 * ratio
    if cn - qn:
        score -= 0.25
    if qg and not cg:
        score -= 0.1
    if not qg and cg:
        score -= 0.02
    return max(score, 0.0)


def match_events(query: str, rows: list[dict], sport: str = "", key: str = "event", limit: int = 6) -> Match:
    scored = sorted(({**r, "score": round(event_score(query, r[key], sport), 4)} for r in rows),
                    key=lambda r: -r["score"])
    scored = [r for r in scored if r["score"] > 0.2][:limit]
    if not scored or scored[0]["score"] < 0.45:
        return Match("none", None, scored)
    best = scored[0]
    second = scored[1]["score"] if len(scored) > 1 else 0.0
    if best["score"] >= 0.6 and best["score"] - second >= 0.12:
        return Match("unique", best, scored)
    return Match("ambiguous", best, scored)


def match_name(query: str, names: list[str]) -> Match:
    """Person/film/sport names: exact folded match, then full-token containment, then fuzzy."""
    qk = name_key(query)
    if not qk:
        return Match("none")
    exact = [n for n in names if name_key(n) == qk]
    if len(exact) == 1:
        return Match("unique", {"name": exact[0], "score": 1.0}, [{"name": exact[0], "score": 1.0}])
    if len(exact) > 1:
        return Match("ambiguous", None, [{"name": n, "score": 1.0} for n in exact])
    qt = set(qk.split())
    contain = [n for n in names if qt <= set(name_key(n).split())]
    if len(contain) == 1:
        return Match("unique", {"name": contain[0], "score": 0.9}, [{"name": contain[0], "score": 0.9}])
    if len(contain) > 1:
        return Match("ambiguous", None, [{"name": n, "score": 0.9} for n in contain][:8])
    fz = sorted(({"name": n, "score": fuzz.WRatio(qk, name_key(n)) / 100.0} for n in names), key=lambda r: -r["score"])
    fz = [r for r in fz if r["score"] >= 0.88][:6]
    if len(fz) == 1 or (len(fz) > 1 and fz[0]["score"] - fz[1]["score"] >= 0.05):
        return Match("unique", fz[0], fz)
    if fz:
        return Match("ambiguous", None, fz)
    return Match("none")


def match_sport(query: Optional[str], sports: list[dict]) -> Match:
    if not query:
        return Match("none")
    names = [s["sport"] for s in sports]
    m = match_name(query, names)
    if m.verdict != "none":
        return m
    # tolerate inflections the planner may produce ("judoka", "fencers", "swimmers", "alpine skiers")
    q = fold(query)
    stem = [n for n in names if fold(n)[:5] == q[:5] or q.startswith(fold(n)[:4]) and len(fold(n)) >= 4]
    if len(stem) == 1:
        return Match("unique", {"name": stem[0], "score": 0.8}, [{"name": stem[0], "score": 0.8}])
    if stem:
        return Match("ambiguous", None, [{"name": n, "score": 0.8} for n in stem])
    return Match("none")


def resolve_games(year: Optional[int], season: Optional[str], games: list[dict],
                  sport_seasons: Optional[list[str]] = None) -> list[dict]:
    """All Games rows matching a year and optional season; when the season is open, prefer the sport's seasons."""
    if year is None:
        return []
    rows = [g for g in games if g["year"] == year and (not season or g["season"] == season)]
    if len(rows) > 1 and sport_seasons:
        rows = [g for g in rows if g["season"] in sport_seasons] or rows
    return rows
