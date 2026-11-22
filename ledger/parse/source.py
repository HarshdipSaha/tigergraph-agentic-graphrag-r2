"""Source records (short documents with `Source:` and `Published:` headers) -> SourceRecord.

Authority policy. A document's authority comes from WHAT KIND of document it is, read from its own `Source:`
line, never from what it says and never from when it was published. The tiers, strongest first:

  1 decision        signed, certified or binding rulings; juries; signed official logs; approved notices
  2 official_record operational records that are not rulings: schedules, registrations, entry certificates,
                    timing exports, access-control logs, operations records, delegation statements
  3 provisional     provisional outputs and drafts: scoreboards, planning drafts, opened inquiries
  4 derived         third-party or automated copies: aggregators, legacy feeds, tourism listings, ticket emails,
                    media feeds
  5 commentary      blogs, fan posts, newsletters, bulletins, headlines, witness notes, models and estimates

Keyword order matters: an explicit decision marker ("signed", "binding", "certified") wins over a weaker word in
the same line ("binding safety bulletin" is tier 1, "local sports bulletin" is tier 5).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from ledger.model import Doc, SourceRecord

AUTHORITY_RULES: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "decision", ("signed", "certified", "binding", "jury", "transfer notice", "approved")),
    (4, "derived", ("aggregator", "legacy", "third-party", "third party", "automated", "tourism", "media feed")),
    (5, "commentary", ("blog", "fan ", "fan account", "social media", "newsletter", "bulletin", "headline",
                       "volunteer", "voice note", "spectator", "coaching", "analytics memo", "stats")),
    (3, "provisional", ("scoreboard", "provisional", "draft", "planning office", "equipment inspector")),
    (2, "official_record", ("registration", "entry certificate", "official timing", "timing", "schedule",
                            "operations", "gate access", "security desk", "federation", "delegation", "control desk",
                            "inspector", "office")),
]
TIER_LABEL = {1: "decision", 2: "official_record", 3: "provisional", 4: "derived", 5: "commentary"}
EVENT_ARTICLE_TIER = 2  # an event article is the organisers' record of the event, not a ruling

_HEADER_RE = re.compile(r"^Source:\s*(?P<src>.+)$", re.M)
_PUB_RE = re.compile(r"^Published:\s*(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{1,2}:\d{2})\s*(?P<tz>[A-Z]{2,5})?\s*"
                     r"\(UTC\s*(?P<sign>[+\-−])\s*(?P<oh>\d{1,2}):(?P<om>\d{2})\)", re.M)


def authority_of(descriptor: str) -> tuple[int, str]:
    d = " " + descriptor.lower() + " "
    for tier, label, words in AUTHORITY_RULES:
        if any(w in d for w in words):
            return tier, label
    return 5, "commentary"


def parse_published(text: str) -> tuple[Optional[str], Optional[int]]:
    m = _PUB_RE.search(text)
    if not m:
        return None, None
    sign = -1 if m["sign"] in ("-", "−") else 1
    off = timedelta(hours=int(m["oh"]), minutes=int(m["om"])) * sign
    tz = timezone(off)
    hh, mm = m["time"].split(":")
    dt = datetime.fromisoformat(m["date"]).replace(hour=int(hh), minute=int(mm), tzinfo=tz)
    return dt.isoformat(), int(dt.timestamp())


def source_from_doc(doc: Doc) -> Optional[SourceRecord]:
    m = _HEADER_RE.search(doc.text)
    if not m:
        return None
    iso, epoch = parse_published(doc.text)
    if iso is None:
        return None
    tier, label = authority_of(m["src"])
    body = doc.text[_PUB_RE.search(doc.text).end():].strip()
    return SourceRecord(doc.doc_id, doc.title, m["src"].strip(), tier, label, iso, epoch, body)
