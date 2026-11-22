"""Deterministic resolution of claims about one subject (no LLM). See docs/ARCHITECTURE.md §5.

Per attribute family:
  1. keep claims known and valid at the as-of instant (published <= t and valid_from <= t); default t = latest;
  2. drop claims superseded by another kept claim; mark copies (DERIVED_FROM) as non-independent;
  3. official value = the strongest kept claim from a tier-1/2 document whose status is not a report, projection,
     unverified witness or opened inquiry. If that claim is an abstention (value unknown), the verdict is
     `not_established`; if no tier-1/2 claim exists, `unofficial_only`.
The event article itself counts as a tier-2 official record (the organisers' record of the event).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from ledger.claims import FAMILY
from ledger.text import fold

WEAK = {"secondary_report", "projection", "unverified", "inquiry_opened"}
LA = timezone(timedelta(hours=-7))


def parse_as_of(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.fromisoformat(s[:10])
        except ValueError:
            return None
    if len(s) <= 10:   # a date: the end of that day, in the Games' local time
        dt = dt.replace(hour=23, minute=59, second=59)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LA)
    return int(dt.timestamp())


def _iso(epoch: Optional[int]) -> Optional[str]:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, LA).isoformat()


def article_claims(article: dict) -> list[dict]:
    out = []
    base = {"doc": article["doc"], "events": [article["doc"]], "authority": 2, "source": "event article",
            "source_title": article["title"], "published": None, "published_epoch": 0, "valid_from_epoch": 0,
            "refers_to_epoch": None, "supersedes": [], "derived_from": [], "basis": "recorded",
            "status": "official_record", "population": None, "subject": article["event"]}
    for colour in ("gold", "silver", "bronze"):
        ms = [m for m in article["medals"] if m["colour"] == colour]
        if ms:
            v = "; ".join(f"{m['athlete']} ({m['noc']})" if m["noc"] else m["athlete"] for m in ms)
            out.append({**base, "claim": f"{article['doc']}#{colour}", "attribute": colour, "value": v,
                        "quote": f"{colour}: {v}"})
    for attr, key in (("venue", "venue"), ("competitors_started", "competitors"), ("nations", "nations"), ("start_time", "date")):
        if article.get(key) not in (None, ""):
            pop = "athletes who competed" if attr == "competitors_started" else None
            out.append({**base, "claim": f"{article['doc']}#{attr}", "attribute": attr, "value": str(article[key]),
                        "population": pop, "quote": f"{key}: {article[key]}"})
    return out


def _vals(v: Optional[str]) -> frozenset[str]:
    return frozenset(fold(x).split(" (")[0].strip() for x in (v or "").split(";") if x.strip())


def resolve_claims(rows: list[dict], article: Optional[dict], as_of: Optional[str]) -> dict:
    t = parse_as_of(as_of)
    claims = list(rows) + (article_claims(article) if article else [])
    if t is not None:
        claims = [c for c in claims if (c["published_epoch"] or 0) <= t and (c["valid_from_epoch"] or 0) <= t]
    superseded = {s for c in claims for s in c["supersedes"]}
    groups: dict[str, list[dict]] = {}
    for c in claims:
        groups.setdefault(FAMILY.get(c["attribute"], c["attribute"]), []).append(c)
    verdicts = {}
    for fam, cs in groups.items():
        kept = sorted((c for c in cs if c["claim"] not in superseded),
                      key=lambda c: (c["authority"], -(c["valid_from_epoch"] or 0)))
        official = next((c for c in kept if c["authority"] <= 2 and c["status"] not in WEAK), None)
        values = sorted({v for c in cs for v in _vals(c["value"])})
        if official is None:
            verdict, value = "unofficial_only", None
        elif official["status"] == "abstention" or official["value"] in (None, ""):
            verdict, value = "not_established", None
        else:
            verdict, value = "official", official["value"]
        verdicts[fam] = {"verdict": verdict, "value": value, "by": official["doc"] if official else None,
                         "by_source": official["source"] if official else None,
                         "effective": _iso(official["valid_from_epoch"]) if official and official["valid_from_epoch"] else None,
                         "claims": len(cs), "distinct_values": values, "conflict": len(values) > 1}
    evidence = []
    for c in sorted(claims, key=lambda c: (FAMILY.get(c["attribute"], c["attribute"]), c["authority"], c["published_epoch"] or 0)):
        e = {"kind": "claim", "doc": c["doc"], "source": c["source"], "tier": c["authority"],
             "published": c["published"], "attribute": c["attribute"], "value": c["value"], "status": c["status"],
             "basis": c["basis"], "quote": c["quote"]}
        if c.get("population"):
            e["population"] = c["population"]
        if c["valid_from_epoch"] and c["source"] != "event article":
            e["valid_from"] = _iso(c["valid_from_epoch"])
        if c["claim"] in superseded:
            e["superseded"] = True
        if c["derived_from"]:
            e["copy_of"] = sorted({x.split("#")[0] for x in c["derived_from"]})
        evidence.append(e)
    return {"as_of": as_of, "verdicts": verdicts, "evidence": evidence}
