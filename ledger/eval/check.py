"""Public-set accuracy, fact by fact (the organisers' stated scoring style). Not on the answer path.

Per question:
- status must match; for `not_in_corpus` that is the whole score;
- every leaf value of the expected answer (names, numbers, years) must appear in the system answer; score =
  found / expected, times a precision factor when the answer is a list longer than the expected list;
- long free-text expected answers (why/explanations) are judged by an LLM against the reference (0, 0.5 or 1).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from ledger.text import fold

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score", "reason"],
                "properties": {"score": {"type": "string", "enum": ["0", "0.5", "1"]}, "reason": {"type": "string"}}}


def leaves(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, dict):
        return [v for k, val in x.items() for v in leaves(val)]
    if isinstance(x, list):
        return [v for i in x for v in leaves(i)]
    if isinstance(x, bool):
        return []
    return [str(x)]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", fold(s).replace("×", "x")).strip()


def _present(fact: str, hay: str) -> bool:
    f = _norm(fact)
    if not f:
        return True
    if re.fullmatch(r"-?\d+(\.\d+)?", f):
        return re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", hay) is not None
    return f in hay


def _list_len(x: Any) -> Optional[int]:
    if isinstance(x, list):
        return len(x)
    if isinstance(x, dict):
        for k in ("rows", "found", "nations"):
            if isinstance(x.get(k), list):
                return len(x[k])
    return None


def score(expected: dict, got: dict, judge=None) -> tuple[float, str]:
    if got["status"] != expected["status"]:
        return 0.0, f"status {got['status']} != {expected['status']}"
    if expected["status"] == "not_in_corpus":
        return 1.0, "not_in_corpus matched"
    exp = expected["answer"]
    if isinstance(exp, str) and len(exp) > 40:
        if judge is None:
            return 0.5, "free text (no judge)"
        return judge(expected, got)
    facts = leaves(exp)
    hay = _norm(json.dumps(got["answer"], ensure_ascii=False) if not isinstance(got["answer"], str) else got["answer"])
    found = sum(1 for f in facts if _present(f, hay))
    s = found / len(facts) if facts else 1.0
    le, lg = _list_len(exp), _list_len(got["answer"])
    if le and lg and lg > le:
        s *= le / lg
    return round(s, 3), f"{found}/{len(facts)} facts" + (f", {lg} items vs {le}" if le and lg and lg != le else "")


def make_judge(llm):
    system = ("You grade a system's answer against a reference answer for a corpus QA benchmark. Score 1 if the "
              "system answer contains all key facts of the reference (wording may differ) and nothing contradicting "
              "it; 0.5 if it has the main fact but misses or garbles part; 0 if wrong or missing.")

    def judge(expected: dict, got: dict) -> tuple[float, str]:
        user = (f"Question: {expected['question']}\nReference: {json.dumps(expected['answer'], ensure_ascii=False)}\n"
                f"System answer: {json.dumps(got['answer'], ensure_ascii=False)}\nSystem explanation: {got.get('explanation', '')}")
        r = llm.json(system, user, JUDGE_SCHEMA, "grade", max_tokens=400)
        return float(r.data["score"]), "judge: " + r.data["reason"][:160]
    return judge
