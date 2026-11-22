"""Film documents -> Film records with directors, release year and parsed budget/gross."""
from __future__ import annotations

import re
from typing import Optional

from ledger.model import Doc, Film, Money
from ledger.parse.infobox import infobox_blocks
from ledger.text import strip_disambiguator

_NUM = r"(\d+(?:[.,]\d+)*)"
_RANGE_RE = re.compile(_NUM + r"\s*(?:[-–—]|to)\s*(?:US\$|\$|£|€|₹|¥)?\s*" + _NUM)
_ONE_RE = re.compile(_NUM)
_MULT = (("billion", 1e9), ("million", 1e6), ("crore", 1e7), ("lakh", 1e5), ("thousand", 1e3))
_YEAR_RE = re.compile(r"\b(18[89]\d|19\d\d|20[0-3]\d)\b")


def _f(x: str) -> float:
    return float(x.replace(",", ""))


def parse_money(raw: str) -> Optional[Money]:
    if not raw or not any(c.isdigit() for c in raw):
        return None
    s = raw.strip()
    low_s = s.lower()
    if "₹" in s or "crore" in low_s or "lakh" in low_s or "rs." in low_s or "inr" in low_s:
        ccy = "INR"
    elif "£" in s:
        ccy = "GBP"
    elif "€" in s:
        ccy = "EUR"
    elif "¥" in s or "yen" in low_s:
        ccy = "JPY"
    elif "$" in s or "usd" in low_s:
        ccy = "USD"
    else:
        ccy = ""
    # First amount expression only: "$13 million[1] (est.)" or "$56–70 million".
    m = _RANGE_RE.search(s)
    if m:
        lo, hi = _f(m.group(1)), _f(m.group(2))
        tail = s[m.end():m.end() + 14].lower()
    else:
        m = _ONE_RE.search(s)
        if not m:
            return None
        lo = hi = _f(m.group(1))
        tail = s[m.end():m.end() + 14].lower()
    mult = 1.0
    for word, factor in _MULT:
        if word in tail:
            mult = factor
            break
    return Money(lo * mult, hi * mult, ccy, raw)


def split_names(v: str) -> list[str]:
    if not v:
        return []
    parts = re.split(r"\s*(?:,|;| and |&)\s*", v)
    out: list[str] = []
    for p in parts:
        # glued names ("Joel CoenEthan Coen")
        out.extend(x for x in re.split(r"(?<=[a-z])(?=[A-Z][a-z])", p) if x)
    return [o.strip() for o in out if o.strip()]


def film_from_doc(doc: Doc) -> Optional[Film]:
    blocks = infobox_blocks(doc.text[:6000])
    fields = next((f for k, f in blocks if k.lower() == "infobox film"), None)
    if fields is None:
        return None
    year = None
    for src in (fields.get("released", ""), doc.title):
        m = _YEAR_RE.search(src)
        if m:
            year = int(m.group(1))
            break
    title = fields.get("name") or strip_disambiguator(doc.title)
    return Film(doc.doc_id, title, year, split_names(fields.get("director", "")),
                parse_money(fields.get("budget", "")), parse_money(fields.get("gross", "")))
