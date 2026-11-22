"""Compose: the second (and last) LLM call, only for answers that are prose — why/how questions, conflicting sources,
office chains, indirect mentions. The model sees only the evidence the graph pinned, and code enforces that every
citation is a pinned document and that the resolver's verdicts are not upgraded."""
from __future__ import annotations

import json
from typing import Any

from ledger.agent.tools import ToolOutput

COMPOSE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["status", "answer", "explanation", "citations"],
    "properties": {
        "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
        "answer": {"type": ["string", "null"]},
        "explanation": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    }}

SYSTEM = """You write the final answer to a question using ONLY the evidence given (graph rows, article passages,
and source-record claims). You never use outside knowledge, and if the corpus and the real world disagree, the
corpus wins.

Status:
- answered: the evidence fully answers the question.
- partial: some of what is asked is in the evidence and some is not; say exactly what is missing.
- not_in_corpus: the evidence does not contain the answer (answer must be null). Never guess or estimate.

For source-record claims:
- tier 1 = signed/certified/binding decisions, 2 = official records (and the event article), 3 = provisional or
  draft, 4 = third-party/automated copies, 5 = blogs, fans, newsletters, headlines, witnesses, models.
- Authority decides, not publication time: a later weak document never overrides an earlier official one.
  "superseded": true means a stronger later record replaced that claim. "copy_of" means the claim repeats
  another document (not independent confirmation).
- Follow the resolver verdicts: verdict "official" gives the official value; "not_established" means the
  official record says the value is unknown — do not present any estimate, projection or witness figure as
  official; "unofficial_only" means only weak claims exist. If the question asks for an official/confirmed value
  and the verdict is not "official", the status is not_in_corpus (explain what the weaker documents claim).
- Keep populations apart (registered entries vs athletes who started vs badge scans; scheduled vs actual time).
- A missing log entry is not proof that something did not happen.
- When a value took effect at a stated time, give that time. When documents disagree, say which one is right and
  why the others differ.

Answer style: direct and complete (all list items, names exactly as written in the evidence, numbers with units).
Explanation: 1-3 sentences on how the evidence supports the answer. Citations: doc ids from the evidence that
support the answer (for conflicts include the documents that lost, when the explanation relies on them)."""


def _compact(outputs: list[ToolOutput]) -> list[dict]:
    blocks = []
    for o in outputs:
        b: dict[str, Any] = {"tool": o.tool, "status": o.status}
        if o.problems:
            b["problems"] = o.problems
        if o.notes:
            b["notes"] = o.notes
        if o.tool == "source_claims":
            b["resolver_verdicts"] = o.data.get("summary", {}).get("verdicts")
            b["as_of"] = o.data.get("summary", {}).get("as_of")
            b["claims"] = o.evidence
        elif o.evidence:
            b["evidence"] = o.evidence
        elif o.data:
            b["rows"] = o.data.get("rows", o.data)
        blocks.append(b)
    return blocks


def compose(llm, question: str, outputs: list[ToolOutput]):
    evidence = _compact(outputs)
    user = f"Question: {question}\n\nEvidence:\n{json.dumps(evidence, ensure_ascii=False, default=str)}"
    r = llm.json(SYSTEM, user, COMPOSE_SCHEMA, "answer", max_tokens=1400)
    pinned = {c for o in outputs for c in o.citations} | {e.get("doc") for o in outputs for e in o.evidence if e.get("doc")}
    data = r.data
    data["citations"] = [c for c in dict.fromkeys(data.get("citations") or []) if c in pinned]
    if data["status"] == "not_in_corpus":
        data["answer"] = None
    return data, r
