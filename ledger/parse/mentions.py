"""List items under headings ("Films directed by Ron Howard", "Filmography") -> Mention records.

This is how a fact that lives only inside another article becomes graph data: the work gets a MENTIONS edge from
the article, with the list heading as the relation. No attributes are invented for a work that has no article.
"""
from __future__ import annotations

import re

from ledger.model import Doc, Mention
from ledger.parse.infobox import prose_of

_ITEM_RE = re.compile(r"^-\s+(?P<item>.+?)\s*\((?:(?P<detail>[^()]*?),\s*)?(?P<year>\d{4})\)\s*$")


def mentions_from_doc(doc: Doc) -> list[Mention]:
    out: list[Mention] = []
    heading = ""
    for line in prose_of(doc.text).split("\n"):
        s = line.strip()
        if not s:
            continue
        m = _ITEM_RE.match(s)
        if m:
            out.append(Mention(doc.doc_id, heading, m["item"].strip(), int(m["year"]), (m["detail"] or "").strip()))
        elif not s.startswith("-") and len(s) <= 80 and not s.endswith("."):
            heading = s
    return out
