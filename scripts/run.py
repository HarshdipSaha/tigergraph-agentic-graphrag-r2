"""Run the agent on a question file and write one answer line per question (checkpointed, never skips a qid).

Usage: python scripts/run.py QUESTIONS.jsonl ANSWERS.jsonl [--backend tigergraph|memory] [--resume]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ledger.agent.pipeline import Agent  # noqa: E402
from ledger.config import settings  # noqa: E402
from ledger.llm import ChatLLM  # noqa: E402

TRACE_KEYS = ("step", "tool", "tigergraph", "query", "params", "rows", "input_tokens", "output_tokens", "ms")


def make_store(backend: str):
    if backend == "memory":
        from ledger.build import load_built
        from ledger.graph.memory import MemoryStore
        g, claims, vecs = load_built()
        return MemoryStore(g, claims, vecs)
    from ledger.graph.tg import TigerGraphStore
    return TigerGraphStore.from_settings()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("answers")
    ap.add_argument("--backend", default=settings.backend)
    ap.add_argument("--resume", action="store_true", help="keep existing answer lines and continue")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    out = Path(a.answers)
    done: dict[str, dict] = {}
    if a.resume and out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get("explanation", "").startswith("System error"):
                    done[r["qid"]] = r
    store = make_store(a.backend)
    if hasattr(store, "warm_up"):
        store.warm_up()
    from ledger.embed import warm
    warm()
    agent = Agent(store, ChatLLM())
    t0 = time.time()
    results = []
    for i, q in enumerate(qs, 1):
        if q["qid"] in done:
            results.append(done[q["qid"]])
            continue
        r = agent.answer(q["qid"], q["question"])
        r["trace"] = [{k: s[k] for k in TRACE_KEYS if k in s} | {k: v for k, v in s.items() if k not in TRACE_KEYS}
                      for s in r["trace"]]
        results.append(r)
        with open(out, "w", encoding="utf-8") as f:   # rewrite every time: a crash never leaves a partial line
            for x in results:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(qs)}] {q['qid']} {r['status']:14s} {r['input_tokens']:>5}+{r['output_tokens']:<4} {r['latency_ms']:>6}ms")
    with open(out, "w", encoding="utf-8") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    missing = {q["qid"] for q in qs} - {r["qid"] for r in results}
    print(f"done: {len(results)} answers in {time.time() - t0:.0f}s; missing qids: {sorted(missing) or 'none'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
