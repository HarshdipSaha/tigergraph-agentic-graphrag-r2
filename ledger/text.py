"""Text normalisation shared by the parsers, the loader and grounding.

These functions operate on corpus strings and on tool arguments produced by the planner. Nothing here inspects the
question text: the brief forbids rules on question wording, so grounding only ever compares a planner-filled slot
against graph catalogs.
"""
from __future__ import annotations

import re
import unicodedata

_DASHES = "‐‑‒–—―−"
_WS_RE = re.compile(r"\s+")
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN_RE = re.compile(r"[a-z0-9+]+(?:\.[0-9]+)?")

# Unit and spelling variants that appear in event names across editions and in source records.
_SYNONYMS = {
    "metres": "metre", "meters": "metre", "meter": "metre", "m": "metre",
    "kilometres": "km", "kilometre": "km", "kilometers": "km", "kilometer": "km",
    "kilograms": "kg", "kilogram": "kg",
    "x": "x", "×": "x",
    "womens": "women", "woman": "women", "female": "women", "ladies": "women",
    "mens": "men", "man": "men", "male": "men",
    "freestyle": "freestyle", "free": "freestyle",
}
GENDERS = ("men", "women", "mixed")


def fold(s: str) -> str:
    """Lowercase, strip accents, unify dashes and whitespace."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    for d in _DASHES:
        s = s.replace(d, "-")
    s = s.replace("×", " x ").replace("’", "'").replace("ø", "o").replace("Ø", "o").replace("ß", "ss")
    s = s.replace("æ", "ae").replace("ł", "l").replace("đ", "d").replace("ı", "i")
    return _WS_RE.sub(" ", s.lower()).strip()


def tokens(s: str) -> list[str]:
    """Normalised content tokens: possessives dropped, numbers de-comma'd, unit synonyms unified."""
    s = fold(s).replace("'s", "s").replace("-", " ")
    s = _NUM_COMMA_RE.sub("", s)
    out = []
    for t in _TOKEN_RE.findall(s):
        out.append(_SYNONYMS.get(t, t))
    return out


def gender_of(s: str) -> str | None:
    toks = set(tokens(s))
    for g in ("mixed", "women", "men"):
        if g in toks:
            return g
    return None


def numbers_in(s: str) -> set[str]:
    return {t for t in tokens(s) if any(c.isdigit() for c in t)}


def name_key(s: str) -> str:
    """Key for person and title matching: folded, punctuation removed."""
    return " ".join(re.findall(r"[a-z0-9]+", fold(s)))


def person_keys(*names: str) -> str:
    """Match key covering every name a person goes by (infobox name, article title), separated by '|'."""
    return " | ".join(dict.fromkeys(k for k in (name_key(n) for n in names if n) if k))


def strip_disambiguator(title: str) -> str:
    """'Jim Gibbons (American politician)' -> 'Jim Gibbons'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
