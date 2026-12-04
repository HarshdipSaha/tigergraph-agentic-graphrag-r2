"""Run fixed RAG and GraphRAG baselines on a question file (for comparison benchmarks).

Usage:
  python scripts/run_baselines.py rag data/questions_public.jsonl results/baselines/rag_public.jsonl
  python scripts/run_baselines.py graphrag data/questions_public.jsonl results/baselines/graphrag_public.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ledger.config import settings  # noqa: E402
from ledger.embed import embed, warm as warm_embed  # noqa: E402
from ledger.graph.store import Traced  # noqa: E402
from ledger.llm import LLMError, make_llm  # noqa: E402

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "answer", "explanation", "citations"],
    "properties": {
        "status": {"type": "string", "enum": ["answered", "partial", "not_in_corpus"]},
        "answer": {"type": ["string", "null"]},
        "explanation": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
}

SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context. Never use outside knowledge; "
    "if the context and the real world disagree, the context wins.\n"
    "Set status to:\n"
    "- 'answered' if the context fully answers the question,\n"
    "- 'partial' if the context establishes part of what is asked and leaves part missing,\n"
    "- 'not_in_corpus' if the context does not contain enough evidence to answer (set answer to null).\n"
    "Be concise and complete: include exact names, NOCs, years, and numbers with units from the context. "
    "Cite the doc_ids from the context that support your answer."
)


def make_store(backend: str):
    if backend == "memory":
        from ledger.build import load_built
        from ledger.graph.memory import MemoryStore
        g, claims, vecs = load_built()
        return MemoryStore(g, claims, vecs)
    from ledger.graph.tg import TigerGraphStore
    return TigerGraphStore.from_settings(max_wait_s=240.0)


def _format_event(ev: dict[str, Any]) -> str:
    medals = ", ".join(
        f"{m.get('colour')}: {m.get('athlete')} ({m.get('noc')})"
        for m in (ev.get("medals") or [])
    )
    parts = [
        f"[{ev.get('doc')}] {ev.get('title')} ({ev.get('games')}, {ev.get('sport')})",
        f"venue={ev.get('venue') or '?'}",
        f"date={ev.get('date') or '?'}",
        f"competitors={ev.get('competitors')}",
        f"nations={ev.get('nations')}",
    ]
    if medals:
        parts.append(f"medals=[{medals}]")
    return " | ".join(parts)


def _format_claim(c: dict[str, Any]) -> str:
    return (
        f"[{c.get('doc')}] {c.get('source')} | published={c.get('published')} | "
        f"{c.get('subject')} {c.get('attribute')}={c.get('value')} ({c.get('status')}) | "
        f"\"{c.get('quote', '')[:240]}\""
    )


def answer_rag(store: Any, llm: Any, qid: str, question: str, k: int = 6) -> dict[str, Any]:
    t0 = time.monotonic()
    trace: list[dict[str, Any]] = []

    def add(step: dict[str, Any]) -> None:
        trace.append({"step": len(trace) + 1, **step})

    db = Traced(store, add)
    te = time.monotonic()
    qv = embed([question])[0].tolist()
    add({"tool": "embed", "tigergraph": False, "ms": int((time.monotonic() - te) * 1000)})

    hits = db.chunk_search(vector=qv, k=k)
    context = "\n\n---\n\n".join(
        f"[{h['doc']}] {h.get('title', '')}"
        + (f" ({h['section']})" if h.get("section") else "")
        + f"\n{h['text']}"
        for h in hits
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        r = llm.json(SYSTEM_PROMPT, user, ANSWER_SCHEMA, "rag_answer", max_tokens=1000)
        add({
            "tool": "llm_answer",
            "tigergraph": False,
            "model": r.model,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "ms": r.ms,
            **({"cost_usd": r.cost_usd} if getattr(r, "cost_usd", None) is not None else {}),
        })
        data = r.data
        status = data["status"]
        answer = None if status == "not_in_corpus" else data["answer"]
        explanation = data["explanation"]
        citations = data["citations"]
        in_tok, out_tok = r.input_tokens, r.output_tokens
    except LLMError as e:
        status, answer, explanation, citations = "not_in_corpus", None, f"System error: {e}", []
        in_tok, out_tok = 0, 0

    return {
        "qid": qid,
        "status": status,
        "answer": answer,
        "explanation": explanation,
        "citations": citations,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": int((time.monotonic() - t0) * 1000),
        "trace": trace,
    }


def answer_graphrag(store: Any, llm: Any, qid: str, question: str, k: int = 5) -> dict[str, Any]:
    t0 = time.monotonic()
    trace: list[dict[str, Any]] = []

    def add(step: dict[str, Any]) -> None:
        trace.append({"step": len(trace) + 1, **step})

    db = Traced(store, add)
    te = time.monotonic()
    qv = embed([question])[0].tolist()
    add({"tool": "embed", "tigergraph": False, "ms": int((time.monotonic() - te) * 1000)})

    hits = db.chunk_search(vector=qv, k=k)
    seed_docs = list(dict.fromkeys(h["doc"] for h in hits))

    events = db.events_by_doc(docs=seed_docs) if seed_docs else []
    claims = db.claims_for(events=seed_docs, person="") if seed_docs else []

    ev_block = "\n".join(_format_event(e) for e in events) if events else "(none)"
    cl_block = "\n".join(_format_claim(c) for c in claims[:20]) if claims else "(none)"
    ch_block = "\n\n---\n\n".join(
        f"[{h['doc']}] {h.get('title', '')}"
        + (f" ({h['section']})" if h.get("section") else "")
        + f"\n{h['text']}"
        for h in hits
    )
    context = (
        f"Graph Event Neighbors:\n{ev_block}\n\n"
        f"Graph Claim Neighbors:\n{cl_block}\n\n"
        f"Retrieved Text Chunks:\n{ch_block}"
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        r = llm.json(SYSTEM_PROMPT, user, ANSWER_SCHEMA, "graphrag_answer", max_tokens=1000)
        add({
            "tool": "llm_answer",
            "tigergraph": False,
            "model": r.model,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "ms": r.ms,
            **({"cost_usd": r.cost_usd} if getattr(r, "cost_usd", None) is not None else {}),
        })
        data = r.data
        status = data["status"]
        answer = None if status == "not_in_corpus" else data["answer"]
        explanation = data["explanation"]
        citations = data["citations"]
        in_tok, out_tok = r.input_tokens, r.output_tokens
    except LLMError as e:
        status, answer, explanation, citations = "not_in_corpus", None, f"System error: {e}", []
        in_tok, out_tok = 0, 0

    return {
        "qid": qid,
        "status": status,
        "answer": answer,
        "explanation": explanation,
        "citations": citations,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": int((time.monotonic() - t0) * 1000),
        "trace": trace,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rag", "graphrag"])
    ap.add_argument("questions")
    ap.add_argument("answers")
    ap.add_argument("--backend", default=settings.backend)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    out = Path(a.answers)
    out.parent.mkdir(parents=True, exist_ok=True)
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
    warm_embed()
    llm = make_llm()
    fn = answer_rag if a.mode == "rag" else answer_graphrag

    t0 = time.time()
    results: list[dict] = []

    def save() -> None:
        with open(out, "w", encoding="utf-8") as f:
            for x in results:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    for i, q in enumerate(qs, 1):
        if q["qid"] in done:
            results.append(done[q["qid"]])
            continue
        r = fn(store, llm, q["qid"], q["question"])
        results.append(r)
        save()
        print(
            f"[{a.mode} {i}/{len(qs)}] {q['qid']} {r['status']:14s} "
            f"{r['input_tokens']:>5}+{r['output_tokens']:<4} {r['latency_ms']:>6}ms",
            flush=True,
        )

    for i, r in enumerate(results):
        if r.get("explanation", "").startswith("System error"):
            q = next(x for x in qs if x["qid"] == r["qid"])
            results[i] = fn(store, llm, q["qid"], q["question"])
            save()

    errors = [r["qid"] for r in results if r.get("explanation", "").startswith("System error")]
    print(f"done {a.mode}: {len(results)} answers in {time.time() - t0:.0f}s; system errors: {errors or 'none'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
