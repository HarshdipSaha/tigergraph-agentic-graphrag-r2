"""Score answers_public.jsonl against questions_public.jsonl; writes results/public_check.json and prints a table.

Usage: python scripts/check_public.py QUESTIONS_PUBLIC.jsonl ANSWERS_PUBLIC.jsonl [--no-judge]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ledger.eval.check import make_judge, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("answers")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "public_check.json"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    exp = {json.loads(l)["qid"]: json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()}
    got = {json.loads(l)["qid"]: json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()}
    judge = None
    if not a.no_judge:
        from ledger.llm import make_llm
        judge = make_judge(make_llm())
    rows, total = [], 0.0
    for qid, e in exp.items():
        g = got.get(qid)
        s, why = (0.0, "missing answer") if g is None else score(e, g, judge)
        total += s
        rows.append({"qid": qid, "score": s, "why": why})
        print(f"{qid} {s:4.2f} {why}")
    acc = 100 * total / len(exp)
    print(f"\naccuracy: {acc:.1f}% over {len(exp)} questions")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"accuracy_pct": round(acc, 1), "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
