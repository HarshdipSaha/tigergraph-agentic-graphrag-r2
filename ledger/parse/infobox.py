"""Infobox blocks: `[Infobox kind]` followed by two-space-indented `key: value` lines.

A document can carry more than one infobox (25 Olympic event pages put the event infobox below a tournament
infobox), so every block is returned, in order.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from ledger.model import Doc


def load_docs(path: str | Path) -> list[Doc]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(Doc(d["doc_id"], d["title"], d["text"], d.get("url"), int(d.get("approx_tokens") or 0),
                           bool(d.get("synthetic"))))
    return out


def infobox_blocks(text: str) -> list[tuple[str, dict[str, str]]]:
    lines = text.split("\n")
    blocks: list[tuple[str, dict[str, str]]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("[") and line.endswith("]") and line[1:].lower().startswith("infobox"):
            kind = line[1:-1].strip()
            fields: dict[str, str] = {}
            j = i + 1
            while j < len(lines) and lines[j].startswith("  "):
                if ":" in lines[j]:
                    k, v = lines[j].strip().split(":", 1)
                    fields.setdefault(k.strip(), v.strip())
                j += 1
            blocks.append((kind, fields))
            i = j
        else:
            i += 1
    return blocks


def first_kind(text: str) -> str | None:
    blocks = infobox_blocks(text[:4000])
    return blocks[0][0].lower() if blocks else None


def prose_of(text: str) -> str:
    """Document text without infobox blocks and without the synthetic-data notice lines."""
    keep = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("[") and s.endswith("]"):
            i += 1
            while i < len(lines) and lines[i].startswith("  "):
                i += 1
            continue
        keep.append(lines[i])
        i += 1
    return "\n".join(keep).strip()


def iter_sections(text: str) -> Iterator[tuple[str, str]]:
    """Split prose into (heading, body) using the corpus convention: a short line without a final full stop,
    followed by body lines. The first section has heading ''."""
    heading, buf = "", []
    for line in prose_of(text).split("\n"):
        s = line.strip()
        is_heading = (0 < len(s) <= 60 and not s.endswith((".", ":", ";", ",", "!", "?")) and "|" not in s
                      and not s.startswith("- ") and not s[:1].isdigit() and len(s.split()) <= 8)
        if is_heading and buf and any(b.strip() for b in buf):
            yield heading, "\n".join(buf).strip()
            heading, buf = s, []
        elif is_heading and not any(b.strip() for b in buf):
            heading = s
        else:
            buf.append(line)
    if any(b.strip() for b in buf):
        yield heading, "\n".join(buf).strip()
