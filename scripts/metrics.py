"""Compute metrics.json from the two answer files (every number is recomputable from them).

Usage: python scripts/metrics.py answers_public.jsonl answers_hidden.jsonl metrics.json [--public-check results/public_check.json]
Cost: an LLM step's provider-reported cost when the trace has one (xAI), otherwise its tokens priced with
LLM_PRICE_IN / LLM_PRICE_OUT (USD per 1M tokens, defaults = Groq gpt-oss-120b).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def pct(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))
    return s[k]


def summarise(rows: list[dict], accuracy: float | None, method: str | None) -> dict:
    n = len(rows)
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    llm_calls = [sum(1 for s in r["trace"] if "input_tokens" in s) for r in rows]
    tg = [sum(1 for s in r["trace"] if s.get("tigergraph")) for r in rows]
    price_in = float(os.getenv("LLM_PRICE_IN", "0.15"))
    price_out = float(os.getenv("LLM_PRICE_OUT", "0.75"))
    out = {
        "questions": n,
        "accuracy_pct": accuracy,
        "not_in_corpus_answers": sum(1 for r in rows if r["status"] == "not_in_corpus"),
        "partial_answers": sum(1 for r in rows if r["status"] == "partial"),
        "input_tokens_total": tin, "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n, 1) if n else 0,
        "latency_ms_avg": round(sum(lat) / n) if n else 0, "latency_ms_p50": pct(lat, 50), "latency_ms_p95": pct(lat, 95),
        "llm_calls_per_question_avg": round(sum(llm_calls) / n, 2) if n else 0,
        "tigergraph_queries_per_question_avg": round(sum(tg) / n, 2) if n else 0,
        "trace_steps_per_question_avg": round(sum(len(r["trace"]) for r in rows) / n, 2) if n else 0,
        "answers_with_tigergraph_step": sum(1 for t in tg if t > 0),
        "total_run_time_s": round(sum(lat) / 1000, 1),
        "cost_usd_total": round(sum(s["cost_usd"] if "cost_usd" in s else
                                    s.get("input_tokens", 0) / 1e6 * price_in + s.get("output_tokens", 0) / 1e6 * price_out
                                    for r in rows for s in r["trace"] if "input_tokens" in s), 4),
    }
    if method:
        out = {**dict(list(out.items())[:2]), "accuracy_method": method, **dict(list(out.items())[2:])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("public")
    ap.add_argument("hidden")
    ap.add_argument("out")
    ap.add_argument("--public-check", default="results/public_check.json")
    a = ap.parse_args()
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []
    acc = None
    if Path(a.public_check).exists():
        acc = json.loads(Path(a.public_check).read_text(encoding="utf-8"))["accuracy_pct"]
    method = ("Fact-level scoring against questions_public.jsonl (scripts/check_public.py): status must match; "
              "every value in the reference answer must appear in ours (extra list items reduce the score); "
              "free-text reference answers graded 0/0.5/1 by an LLM judge given the reference.")
    m = {"public": summarise(load(a.public), acc, method), "hidden": summarise(load(a.hidden), None, None)}
    Path(a.out).write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
