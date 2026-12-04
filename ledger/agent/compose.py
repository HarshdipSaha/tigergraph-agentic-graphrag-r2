"""Compose: the second (and last) LLM call, only for answers that are prose — why/how questions, conflicting sources,
office chains, indirect mentions. The model sees only the evidence the graph pinned, and code enforces that every
citation is a pinned document and that the resolver's verdicts are not upgraded."""
from __future__ import annotations

import json
from typing import Any

from ledger.agent.tools import ToolOutput

COMPOSE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["asked_values", "missing_values", "status", "answer", "official_record", "explanation", "citations"],
    "properties": {
        "asked_values": {"type": "array", "items": {"type": "string"}},
        "missing_values": {"type": "array", "items": {"type": "string"}},
        "official_record": {"type": ["string", "null"]},
        "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
        "answer": {"type": ["string", "null"]},
        "explanation": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    }}

SYSTEM = """You write the final answer to a question using ONLY the evidence given (graph rows, article passages,
and source-record claims). You never use outside knowledge, and if the corpus and the real world disagree, the
corpus wins.

asked_values: the separate things the question asks for, one short item each (e.g. ["names of the two athletes"],
["what the accounts say", "what is confirmed"], ["registered entries", "athletes who competed"]). A yes/no or why
question asks for one thing: its answer.
missing_values: the asked_values the evidence does not establish. Describing an absence does NOT establish a value:
if the evidence says a value is unknown, unpublished, unrecorded, unverified, anonymous or not established, that
asked value is missing, even though you can explain why. Invented examples:
  - "Which official was on duty?" + "the roster does not name the official" -> missing ["the official's name"].
  - "What did reports say, and what was confirmed?" + reports exist, the official check confirms nothing ->
    missing ["what was confirmed"] (the reports part is established).
  - "Did the delay happen because of rain?" + a log stating the cause -> nothing missing.
In source-record questions only: "what is confirmed" asks for the confirmed fact itself. If the official record is
silent about it or confirms nothing, that asked value is missing, even though you can report the silence and the
weaker accounts. Ordinary article text, lists and mentions need no tier: they establish what they state.
A yes/no or why question that the evidence answers has no missing values.

Status:
- answered: the evidence establishes everything the question asks for (missing_values is empty).
- partial: some asked-for values are established and some are not; the answer says what is missing.
- not_in_corpus: nothing the question asks for is established (answer must be null). Never guess or estimate.

For source-record claims:
- tier 1 = signed/certified/binding decisions, 2 = official records (and the event article), 3 = provisional or
  draft, 4 = third-party/automated copies, 5 = blogs, fans, newsletters, headlines, witnesses, models.
- Authority decides, not publication time: a later weak document never overrides an earlier official one.
  "SUPERSEDED" means a stronger later record replaced that claim. "copy of" means the claim repeats another
  document (not independent confirmation).
- Follow the resolver verdicts: verdict "official" gives the official value; "not_established" means the
  official record says the value is unknown — do not present any estimate, projection or witness figure as
  official; "unofficial_only" means only weak claims exist. If the question asks for an official/confirmed value
  and the verdict is not "official", the status is not_in_corpus (explain what the weaker documents claim).
- Keep populations apart (registered entries vs athletes who started vs badge scans; scheduled vs actual time).
- A missing log entry is not proof that something did not happen.
- When a value took effect at a stated time, give that time. When documents disagree, say which one is right and
  why the others differ.
- When the question is about a disputed or reported value (does a document establish X, is a claim correct, who
  was officially placed, where was it held), the answer itself states the official value (the name, place, number
  or time from the winning record), the record that made it official and when it took effect, and what the other
  document got wrong. Example shape (invented): "No. The newsletter repeats an early draft; the signed federation
  record (3 May, 10:00) set the figure at Z."

When the answer rejects or corrects a figure, name or claim, the answer field itself states the correct value: if a
document put someone or something in a disputed place or slot, name who or what officially holds that same place.

When reporting rival accounts, give each account's own value with its unit and source, one by one (e.g. "a
12-minute delay (unverified fan post); a 15-minute delay (volunteer note)"), never merged into a range.
Answer style: direct and complete, in 1-4 sentences: every fact the question asks for, names exactly as written in
the evidence (with NOC when given), numbers with units. For a "why" question give the cause AND its outcome (e.g.
who was disqualified, for what, and the resulting medal order). For an official value or an "as of" question, the
answer itself (not only the explanation) names the record in force and when it took effect, e.g. "X; set by the
signed assignment of <date>, in force from then". For counts, the answer itself also gives the closely related
figures the same official record states (e.g. the number of nations next to the number of athletes). For office
questions give names in order and computed lengths in years.
official_record: when the answer rests on an official source record (tier 1-2) or the question asks what was
official/in force at a time, name that record and when it took effect, e.g. "signed venue assignment v2.0, in force
from 3 May 2030 10:00" (invented); otherwise null.
Explanation: 1-3 sentences on how the evidence supports the answer. Citations: doc ids from the evidence that
support the answer. For source-record questions cite every document that states a value for what was asked: the
winning record, the event article, and also the documents that lost, were superseded, copied it, or gave rival or
unverified accounts."""


def _t(iso: Any) -> str:
    """'2028-07-23T22:15:00-07:00' -> '2028-07-23 22:15 (UTC-07:00)'; anything else unchanged."""
    s = str(iso or "")
    if len(s) >= 16 and s[10] == "T":
        tz = s[19:] if len(s) > 19 else ""
        return f"{s[:10]} {s[11:16]}" + (f" (UTC{tz})" if tz else "")
    return s


def _claim_line(e: dict) -> str:
    v = e.get("value")
    parts = [f"[{e['doc']}] tier {e['tier']} | {e['source']}", f"published {_t(e.get('published'))}" if e.get("published") else "event article",
             f"{e['attribute']} = {v if v not in (None, '') else '(no value)'}", f"status {e['status']}"]
    if e.get("population"):
        parts.append(f"population: {e['population']}")
    if e.get("valid_from"):
        parts.append(f"valid from {_t(e['valid_from'])}")
    if e.get("superseded"):
        parts.append("SUPERSEDED by a stronger later record")
    if e.get("copy_of"):
        parts.append("copy of " + ", ".join(e["copy_of"]))
    return " | ".join(parts) + f' | "{e["quote"]}"'


def _evidence_text(outputs: list[ToolOutput]) -> str:
    """Compact, line-oriented evidence: about half the tokens of the JSON form, same content."""
    out: list[str] = []
    for o in outputs:
        out.append(f"## tool {o.tool} ({o.status})")
        for p in o.problems:
            out.append("problem: " + json.dumps(p, ensure_ascii=False, default=str)[:300])
        for n in o.notes:
            out.append("note: " + n)
        if o.tool == "source_claims":
            summ = o.data.get("summary", {})
            if summ.get("as_of"):
                out.append(f"as of: {summ['as_of']}")
            out.append("resolver verdicts (per attribute):")
            for fam, v in (summ.get("verdicts") or {}).items():
                eff = f", in force from {_t(v['effective'])}" if v.get("effective") else ""
                by = f" by {v['by']} ({v['by_source']}){eff}" if v.get("by") else ""
                out.append(f"- {fam}: {v['verdict']}" + (f" = {v['value']}" if v.get("value") else "") + by
                           + f"; values seen: {', '.join(v['distinct_values'][:6])}")
            out.append("claims:")
            for e in o.evidence:
                if e.get("kind") == "claim":
                    out.append("- " + _claim_line(e))
            for e in o.evidence:
                if e.get("kind") == "passage":
                    out.append(f"article passage [{e['doc']}] {e.get('section') or ''}: {e['text']}")
        elif o.evidence:
            for e in o.evidence:
                if e.get("kind") == "passage":
                    out.append(f"passage [{e['doc']}] {e.get('title', '')} / {e.get('section') or ''}: {e['text']}")
                else:
                    out.append(json.dumps({k: v for k, v in e.items() if v not in (None, "", [])}, ensure_ascii=False, default=str))
        elif o.data:
            out.append("rows: " + json.dumps(o.data.get("rows", o.data), ensure_ascii=False, default=str))
    return "\n".join(out)


def compose(llm, question: str, outputs: list[ToolOutput], note: str = ""):
    user = f"Question: {question}\n\nEvidence:\n{_evidence_text(outputs)}" + (f"\n\nChecker note: {note}" if note else "")
    r = llm.json(SYSTEM, user, COMPOSE_SCHEMA, "answer", max_tokens=900)
    pinned = {c for o in outputs for c in o.citations} | {e.get("doc") for o in outputs for e in o.evidence if e.get("doc")}
    data = r.data
    data["citations"] = [c for c in dict.fromkeys(data.get("citations") or []) if c in pinned]
    data["status"] = derive_status(data)
    if data["status"] == "not_in_corpus":
        data["answer"] = None
    else:
        rec = (data.get("official_record") or "").strip()
        sourced = any(o.tool == "source_claims" for o in outputs)   # only source records have an "official record"
        if sourced and rec and _novel(rec, data["answer"] or ""):
            data["answer"] = f"{data['answer'].rstrip().rstrip('.')} (official record: {rec})."
    return data, r


def _novel(record: str, answer: str) -> bool:
    """True when the answer does not already name the record's date/time (avoid saying it twice)."""
    import re
    marks = re.findall(r"\b\d{1,2}[:.]\d{2}\b|\b\d{1,2} (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b\d{4}-\d{2}-\d{2}\b",
                       record.lower())
    a = answer.lower()
    return not marks or not any(m in a for m in marks)


def derive_status(data: dict) -> str:
    """Status from what was asked vs what the evidence establishes, not from the model's overall impression."""
    asked = [x for x in data.get("asked_values") or [] if str(x).strip()]
    missing = [x for x in data.get("missing_values") or [] if str(x).strip()]
    if data.get("answer") in (None, "") or (asked and len(missing) >= len(asked)):
        return "not_in_corpus"
    if missing:
        return "partial"
    return "answered" if asked or data.get("status") != "not_in_corpus" else "not_in_corpus"
