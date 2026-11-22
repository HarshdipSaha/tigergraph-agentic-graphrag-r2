"""Olympic event and tournament documents -> Event records with every medal slot, team members and results rows.

Corpus facts this module handles (see docs/ARCHITECTURE.md §2):
- medal slots gold/gold2/silver/silver2/silver3/bronze/bronze2 with NOC keys in three spellings;
- tournament infoboxes (tennis, football, handball, water polo, field hockey, ice hockey, rugby) whose result
  fields are champion/winners/champions/champion_other/second/runner/third;
- team member strings joined by ", ", " / ", or with no separator at all ("Kim Je-deokKim Woo-jin");
- pipe-delimited results tables with DSQ/DNF/DNS rows;
- the title is authoritative for sport, year, season and event name (the `games` field disagrees on 4 pages).
"""
from __future__ import annotations

import re
from typing import Optional

from ledger.model import Doc, Event, Medal, ResultRow
from ledger.parse.infobox import infobox_blocks, prose_of
from ledger.text import fold

TITLE_RE = re.compile(
    r"^(?P<sport>.+?) at the (?P<year>\d{4}) (?P<season>Summer|Winter) Olympics\s*[‐-―−\-]\s*(?P<event>.+)$")
INT_RE = re.compile(r"^\s*(\d[\d,]*)\s*$")
LEAD_INT_RE = re.compile(r"^\s*(\d[\d,]*)")
YEAR_RE = re.compile(r"^\s*(\d{4})\s*$")

TOURNAMENT_SLOTS = {
    "gold": ("winners", "champion", "champions", "champion_other", "champ"),
    "silver": ("second", "second_other", "runner", "runnerup"),
    "bronze": ("third", "third_other"),
}
# Event-name words that mark a team or crew event. Single sculls is a one-person boat.
TEAM_WORDS = ("relay", "team", "doubles", "pairs", "pair", "duet", "synchronized", "synchronised", "madison",
              "two-man", "four-man", "two-woman", "four-woman", "double sculls", "quadruple", "coxless", "coxed",
              "eight", "fours", "four ", "k-2", "k-4", "c-2", "c-4", "tournament", "team sprint", "trio", "group")
SURNAME_PREFIXES = ("Mc", "Mac", "De", "Di", "Da", "Du", "Le", "La", "Van", "Von", "O'", "D'", "St")
FLAGS = ("DSQ", "DQ", "DNF", "DNS", "NM", "DNA", "AC", "NR")


def parse_int(v: Optional[str]) -> Optional[int]:
    if v is None:
        return None
    m = INT_RE.match(v)
    return int(m.group(1).replace(",", "")) if m else None


def parse_lead_int(v: Optional[str]) -> Optional[int]:
    if not v:
        return None
    m = LEAD_INT_RE.match(v)
    return int(m.group(1).replace(",", "")) if m else None


def parse_year(v: Optional[str]) -> Optional[int]:
    if v is None:
        return None
    m = YEAR_RE.match(v)
    return int(m.group(1)) if m else None


def is_team_event(event_name: str, fields: dict[str, str], kind: str) -> bool:
    if kind == "tournament" or fields.get("teams"):
        return True
    comp = fields.get("competitors", "").lower()
    if any(w in comp for w in ("teams", "pairs", "boats", "crews", "duets")):
        return True
    name = " " + fold(event_name) + " "
    if "single sculls" in name:
        return False
    return any(w in name for w in TEAM_WORDS)


def _camel_split(s: str) -> list[str]:
    """Split names glued without a separator at a lower->upper boundary, keeping Mc/Mac/De/Van prefixes."""
    parts, start = [], 0
    for i in range(1, len(s)):
        a, b = s[i - 1], s[i]
        if a.islower() and b.isupper():
            seg = s[start:i]
            last_word = seg.split(" ")[-1]
            if last_word in SURNAME_PREFIXES or last_word.endswith("'"):
                continue
            parts.append(seg)
            start = i
    parts.append(s[start:])
    return [p.strip() for p in parts if p.strip()]


def split_members(raw: str) -> list[str]:
    s = raw.strip().replace("*", "")
    s = re.sub(r"^([A-Z]{3})(?=[A-Z][a-z])", "", s)      # glued NOC prefix: "USANathan Chen"
    s = re.sub(r"^([A-Z]{3}) (?=[A-Z])", "", s)            # spaced NOC prefix: "CZE Kateřina ..."
    if "," in s:
        pieces = [p for p in re.split(r"\s*,\s*", s)]
    elif " / " in s:
        pieces = s.split(" / ")
    else:
        pieces = [s]
    out = []
    for p in pieces:
        out.extend(_camel_split(p))
    return [p.strip(" .;") for p in out if p.strip(" .;")]


def _noc(fields: dict[str, str], colour: str, slot: int) -> str:
    if slot == 1:
        return fields.get(f"{colour}NOC", "")
    return fields.get(f"{colour}NOC{slot}") or fields.get(f"{colour}{slot}NOC", "")


def medals_from_fields(fields: dict[str, str], team: bool, kind: str) -> list[Medal]:
    out: list[Medal] = []
    for colour in ("gold", "silver", "bronze"):
        found = False
        for slot in (1, 2, 3):
            key = colour if slot == 1 else f"{colour}{slot}"
            v = fields.get(key, "").strip()
            if not v:
                continue
            found = True
            noc = _noc(fields, colour, slot)
            if team and kind == "event":
                members = split_members(v)
                for m in members:
                    out.append(Medal(colour, slot, m, noc, True, v))
            else:
                out.append(Medal(colour, slot, v, noc or (v if kind == "tournament" else ""), team, v if team else ""))
        if not found and kind == "tournament":
            for key in TOURNAMENT_SLOTS[colour]:
                v = fields.get(key, "").strip()
                if v:
                    out.append(Medal(colour, 1, v, v, True, v))
                    break
    return out


def parse_results(prose: str) -> list[ResultRow]:
    """First pipe table whose header names a rank column."""
    rows: list[ResultRow] = []
    lines = prose.split("\n")
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3 or not any(c.lower() in ("rank", "place", "pos", "position") for c in cells):
            continue
        header = [c.lower() for c in cells]

        def col(*names: str) -> Optional[int]:
            for n in names:
                for j, h in enumerate(header):
                    if h == n or h.startswith(n):
                        return j
            return None
        ci_rank = col("rank", "place", "pos")
        ci_name = col("athlete", "name", "competitor", "rider", "boxer", "fencer", "shooter", "wrestler", "team", "player", "crew", "pair")
        ci_noc = col("nation", "country", "noc")
        mark_cols = [j for j, h in enumerate(header) if j not in (ci_rank, ci_name, ci_noc)]
        for row in lines[i + 1:]:
            if "|" not in row:
                break
            c = [x.strip() for x in row.split("|")]
            if len(c) != len(cells):
                continue
            rank = c[ci_rank] if ci_rank is not None else ""
            flag = rank if rank.upper() in FLAGS else ""
            rows.append(ResultRow(rank, c[ci_name] if ci_name is not None else "", c[ci_noc] if ci_noc is not None else "",
                                  c[mark_cols[0]] if mark_cols else "", flag))
        break
    return rows


def event_from_doc(doc: Doc) -> Optional[Event]:
    m = TITLE_RE.match(doc.title)
    if not m:
        return None
    blocks = infobox_blocks(doc.text)
    fields, kind = None, "event"
    for k, f in blocks:
        if k.lower() == "infobox olympic event":
            fields = f
            break
    if fields is None and blocks:
        fields, kind = blocks[0][1], "tournament"
        if "gold" in fields:          # tennis tournament infoboxes carry event-style medal fields
            kind = "event"
    if fields is None:
        fields, kind = {}, "event"     # 6 cycling pages have no infobox; keep them as events without facts
    event_name = m["event"].strip()
    team = is_team_event(event_name, fields, kind)
    prose = prose_of(doc.text)
    return Event(
        doc_id=doc.doc_id, title=doc.title, sport=m["sport"].strip(), event_name=event_name, year=int(m["year"]),
        season=m["season"], venue=fields.get("venue") or fields.get("venues", ""),
        date_text=fields.get("date") or fields.get("dates", ""),
        competitors=parse_lead_int(fields.get("competitors")), competitors_raw=fields.get("competitors", ""),
        nations=parse_int(fields.get("nations")), prev_year=parse_year(fields.get("prev")),
        next_year=parse_year(fields.get("next")), is_team=team, kind=kind, synthetic=doc.synthetic,
        medals=medals_from_fields(fields, team, kind), results=parse_results(prose))
