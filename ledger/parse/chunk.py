"""Section-aware chunking of document prose for passage retrieval."""
from __future__ import annotations

from ledger.model import Chunk, Doc
from ledger.parse.infobox import iter_sections

MAX_WORDS = 170


def chunks_of(doc: Doc) -> list[Chunk]:
    out: list[Chunk] = []
    n = 0
    for heading, body in iter_sections(doc.text):
        paras = [p.strip() for p in body.split("\n") if p.strip()]
        buf: list[str] = []
        count = 0
        for p in paras:
            w = len(p.split())
            if buf and count + w > MAX_WORDS:
                out.append(Chunk(f"{doc.doc_id}:{n}", doc.doc_id, n, heading, "\n".join(buf)))
                n += 1
                buf, count = [], 0
            if w > MAX_WORDS * 2:   # very long paragraph: split by sentences
                sent, c = [], 0
                for s in p.replace(". ", ".\u0000").split("\u0000"):
                    sw = len(s.split())
                    if sent and c + sw > MAX_WORDS:
                        out.append(Chunk(f"{doc.doc_id}:{n}", doc.doc_id, n, heading, " ".join(sent)))
                        n += 1
                        sent, c = [], 0
                    sent.append(s)
                    c += sw
                if sent:
                    buf, count = [" ".join(sent)], c
                continue
            buf.append(p)
            count += w
        if buf:
            out.append(Chunk(f"{doc.doc_id}:{n}", doc.doc_id, n, heading, "\n".join(buf)))
            n += 1
    return out
