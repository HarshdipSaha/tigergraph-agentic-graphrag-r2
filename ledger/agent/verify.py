"""Verifier: zero-token checks on a finished answer, and the repairs they allow (one round, then accept).

Checks (all in code, no model call):
  scope       structured rows fall outside the span of years the question names -> fix the year range, re-run the tool
  grounding   names / numbers in a composed answer that occur nowhere in the evidence or question -> one re-compose
              with the offending items as the observation
  confirmed   an asked "official / confirmed" value with no official verdict from the resolver -> that value is missing
  citations   source-record answers cite every record whose value the answer states, plus the records those copy
              or supersede (row-linked citations, not only what the model listed)
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ledger.claims import FAMILY
from ledger.text import fold

YEAR = re.compile(r"\b(18[89]\d|19\d\d|20[0-4]\d)\b")
NUM = re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*(?![\w])")
NAME = re.compile(r"\b[A-Z][\w'’\-]+(?:\s+(?:[A-Z][\w'’\-]+|de|da|van|von|der|di|du|le|la)){1,4}")
LEAD = {"the", "a", "an", "no", "yes", "in", "on", "at", "by", "for", "of", "and", "but", "or", "because", "while",
        "however", "according", "after", "before", "during", "both", "only", "since", "this", "that", "these", "those",
        "his", "her", "their", "its", "it", "he", "she", "they", "official", "officially", "games", "olympics",
        "olympic", "summer", "winter", "men's", "women's", "mixed", "january", "february", "march", "april", "may",
        "june", "july", "august", "september", "october", "november", "december", "pdt", "utc", "la", "la28", "noc"}
CONFIRM = re.compile(r"confirm|official|verified|certif|in force|establish", re.I)


# ------------------------------------------------------------------------------------------------ scope (rows)

def scope_fix(question: str, outputs: list) -> Optional[tuple[int, dict]]:
    """If an event_results lookup returned editions outside the years the question names, return (index, new args)."""
    years = sorted({int(y) for y in YEAR.findall(question)})
    if len(years) < 2:
        return None
    lo, hi = years[0], years[-1]
    for i, o in enumerate(outputs):
        if o.tool != "event_results" or o.args.get("years") or o.args.get("relative_to"):
            continue
        rows = (o.data or {}).get("rows") or []
        if any(r["year"] < lo or r["year"] > hi for r in rows):
            a = dict(o.args)
            a["year_from"], a["year_to"] = lo, hi
            return i, a
    return None


# ------------------------------------------------------------------------------------------------ grounding

def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", fold(s)))


def ungrounded(answer: Any, evidence_text: str, question: str) -> dict:
    """Multi-word names and numbers in a composed answer that occur nowhere in the evidence or the question."""
    text = answer if isinstance(answer, str) else ("" if answer is None else str(answer))
    pool = evidence_text + "\n" + question
    toks = _tokens(pool)
    pool_nums = {n.replace(",", "") for n in NUM.findall(pool)}
    pool_nums |= {x for n in NUM.findall(pool) for x in re.split(r"[-:/]", n)}
    pool_digits = set(re.findall(r"\d+(?:\.\d+)?", pool))
    names = []
    for m in NAME.finditer(text):
        words = [w for w in re.split(r"\s+", m.group(0)) if w]
        while words and fold(words[0]).strip("'’") in LEAD:
            words = words[1:]
        if len(words) < 2:
            continue
        name_toks = [t for w in words for t in re.findall(r"[a-z0-9]+", fold(re.sub(r"['’]s$", "", w))) if len(t) > 2]
        if name_toks and not all(t in toks for t in name_toks):
            names.append(" ".join(words))
    nums = []
    for n in NUM.findall(text):
        v = n.replace(",", "")
        if v in pool_nums or v in pool_digits:
            continue
        try:
            if float(v.replace(":", ".")) <= 12 and "." not in v and ":" not in v:
                continue        # small counts are usually computed ("two athletes", "3 golds")
        except ValueError:
            pass
        nums.append(n)
    return {"names": list(dict.fromkeys(names))[:6], "numbers": list(dict.fromkeys(nums))[:6]}


# ------------------------------------------------------------------------------------------------ confirmed values

def unconfirmed(data: dict, outputs: list) -> list[str]:
    """Asked values that request an official/confirmed fact when no source-record family the records discuss has
    an official verdict. Ordinary article questions (no source_claims output) are never touched."""
    sc = [o for o in outputs if o.tool == "source_claims" and o.data.get("summary")]
    if not sc:
        return []
    asked = [x for x in data.get("asked_values") or [] if CONFIRM.search(str(x))]
    if not asked:
        return []
    text = fold(f"{data.get('answer') or ''} {data.get('explanation') or ''}")
    touched_any = False
    for o in sc:
        summ = o.data["summary"]
        # the families the answer talks about: a source record's value (or its number) appears in the answer
        touched = {FAMILY.get(e["attribute"], e["attribute"]) for e in summ.get("evidence", [])
                   if e.get("kind") == "claim" and e.get("source") != "event article" and _loose_in(e.get("value"), text)}
        touched_any = touched_any or bool(touched)
        for fam in touched:
            if (summ.get("verdicts") or {}).get(fam, {}).get("verdict") == "official":
                return []
    if not touched_any:
        return []
    missing = {fold(str(x)) for x in data.get("missing_values") or []}
    return [x for x in asked if fold(str(x)) not in missing]


def _loose_in(value: Optional[str], text: str) -> bool:
    """Value match that also accepts the value's number alone ("14 minutes" ~ "11-14 minutes")."""
    if _value_in(value, text):
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", str(value or ""))
    return len(nums) == 1 and not re.fullmatch(r"(?:18|19|20)\d\d", nums[0]) and \
        re.search(rf"(?<![\d.]){re.escape(nums[0])}(?![\d])", text) is not None


# ------------------------------------------------------------------------------------------------ citations

def _value_in(value: Optional[str], text: str) -> bool:
    if not value:
        return False
    for part in str(value).split(";"):
        v = fold(part.split(" (")[0]).strip()
        if not v:
            continue
        if re.fullmatch(r"[\d.,:]+", v):
            if re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", text):
                return True
        elif len(v) >= 4 and v in text:
            return True
        else:
            last = v.split()[-1] if v.split() else ""
            if len(v.split()) >= 2 and len(last) >= 5 and re.search(rf"\b{re.escape(last)}\b", text):
                return True
    return False


def claim_citations(outputs: list, answer: Any, explanation: str, cited: list[str]) -> list[str]:
    """Row-linked citations for source-record answers: every record stating a value the answer gives, and the records
    linked to a cited one by DERIVED_FROM (copies) or SUPERSEDES."""
    text = fold(f"{answer if answer is not None else ''} {explanation or ''}")
    out = list(cited)
    for o in outputs:
        if o.tool != "source_claims":
            continue
        claims = [e for e in o.evidence if e.get("kind") == "claim"]
        for e in claims:
            if e.get("source") == "event article":
                continue
            if _value_in(e.get("value"), text) and e["doc"] not in out:
                out.append(e["doc"])
        art = (o.data or {}).get("event_doc")
        if art and art not in out and any(e.get("source") == "event article" and _value_in(e.get("value"), text)
                                          and FAMILY.get(e["attribute"], e["attribute"]) in _families(claims, out)
                                          for e in claims):
            out.append(art)
        for e in claims:   # copies of cited records, and the records a cited copy repeats
            for src in e.get("copy_of") or []:
                if e["doc"] in out and src not in out and src in {c["doc"] for c in claims}:
                    out.append(src)
    return out


def _families(claims: list[dict], docs: list[str]) -> set[str]:
    return {FAMILY.get(e["attribute"], e["attribute"]) for e in claims if e["doc"] in docs and e.get("source") != "event article"}
