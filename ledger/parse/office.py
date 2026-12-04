"""Officeholder infoboxes -> one OfficeTerm per numbered block.

The unnumbered block (index 0) is the most recent office (Angus King: Senate). Numbered blocks `order1`,
`office2`, `term_start3`, ... can have gaps, and the same office can recur (several presidencies).
"""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from ledger.model import Doc, OfficeTerm
from ledger.parse.infobox import infobox_blocks
from ledger.text import strip_disambiguator

_FIELD_RE = re.compile(r"^(order|office|term_start|term_end|predecessor|successor|jr/sr|state|title)(\d*)$")
_ORDINAL_RE = re.compile(r"^(?:the\s+)?\d+(?:st|nd|rd|th)\s+", re.I)
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}


def parse_date(s: str) -> Optional[date]:
    s = (s or "").strip().replace(",", " ")
    if not s:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    toks = s.split()
    day = month = year = None
    for t in toks:
        tl = t.lower().strip(".")
        if tl in _MONTHS:
            month = _MONTHS[tl]
        elif t.isdigit() and len(t) == 4:
            year = int(t)
        elif t.isdigit() and 1 <= int(t) <= 31:
            day = int(t)
    if year and month:
        return date(year, month, day or 1)
    if year:
        return date(year, 1, 1)
    return None


def normalise_office(raw: str, state: str = "") -> str:
    s = _ORDINAL_RE.sub("", (raw or "").strip())
    s = re.sub(r"\s+", " ", s)
    if state and "senator" in s.lower() and state.lower() not in s.lower():
        s = f"{s} from {state}"
    return s


def terms_from_doc(doc: Doc) -> list[OfficeTerm]:
    blocks = infobox_blocks(doc.text[:8000])
    fields = next((f for k, f in blocks if k.lower() == "infobox officeholder"), None)
    if fields is None:
        return []
    by_index: dict[int, dict[str, str]] = {}
    for k, v in fields.items():
        m = _FIELD_RE.match(k)
        if m:
            by_index.setdefault(int(m[2] or 0), {})[m[1]] = v
    person = fields.get("name") or strip_disambiguator(doc.title)
    out = []
    for idx in sorted(by_index):
        f = by_index[idx]
        raw_office = f.get("office") or f.get("order") or f.get("title") or f.get("jr/sr", "")
        if not raw_office and not f.get("term_start"):
            continue
        start, end = parse_date(f.get("term_start", "")), parse_date(f.get("term_end", ""))
        days = (end - start).days if start and end else None
        out.append(OfficeTerm(
            term_id=f"{doc.doc_id}#{idx}", alias=strip_disambiguator(doc.title), person=person, person_doc=doc.doc_id,
            office=normalise_office(raw_office, f.get("state", "")), office_raw=raw_office, index=idx,
            start=f.get("term_start", ""), end=f.get("term_end", ""),
            start_iso=start.isoformat() if start else None, end_iso=end.isoformat() if end else None, days=days,
            predecessor=f.get("predecessor", ""), successor=f.get("successor", "")))
    return out
