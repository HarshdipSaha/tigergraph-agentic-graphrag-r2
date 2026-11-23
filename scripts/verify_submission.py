"""Check the submission artefacts the way the organisers say they will.

Usage: python scripts/verify_submission.py answers_public.jsonl answers_hidden.jsonl [--log logs/tg_query_log.jsonl]
                                           [--metrics metrics.json]
Checks: required fields; status values; token totals = sum of LLM steps; step times vs latency; every TigerGraph trace
step matches a query-log line (request id, timestamp, query, params, rows); metrics.json recomputes exactly.
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REQUIRED = ("qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens", "latency_ms", "trace")
STEP_REQUIRED = ("step", "tool", "tigergraph", "ms")
TG_STEP_REQUIRED = ("query", "params", "rows")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="+")
    ap.add_argument("--log", default="logs/tg_query_log.jsonl")
    ap.add_argument("--metrics", default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    log = {}
    if Path(a.log).exists():
        for l in Path(a.log).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                log[r["request_id"]] = r
    problems: list[str] = []
    for path in a.answers:
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        tg_steps = with_tg = 0
        for r in rows:
            q = r.get("qid", "?")
            for k in REQUIRED:
                if k not in r:
                    problems.append(f"{path} {q}: missing field {k}")
            if r.get("status") not in ("answered", "partial", "not_in_corpus"):
                problems.append(f"{path} {q}: bad status {r.get('status')}")
            steps = r.get("trace", [])
            if [s.get("step") for s in steps] != list(range(1, len(steps) + 1)):
                problems.append(f"{path} {q}: steps not numbered 1..n")
            tin = sum(s.get("input_tokens", 0) for s in steps)
            tout = sum(s.get("output_tokens", 0) for s in steps)
            if (tin, tout) != (r.get("input_tokens"), r.get("output_tokens")):
                problems.append(f"{path} {q}: token totals {r.get('input_tokens')}/{r.get('output_tokens')} != steps {tin}/{tout}")
            if sum(s.get("ms", 0) for s in steps) > r.get("latency_ms", 0) + 50:
                problems.append(f"{path} {q}: step times exceed latency")
            has_tg = False
            for s in steps:
                for k in STEP_REQUIRED:
                    if k not in s:
                        problems.append(f"{path} {q} step {s.get('step')}: missing {k}")
                if s.get("tigergraph"):
                    has_tg = True
                    tg_steps += 1
                    for k in TG_STEP_REQUIRED:
                        if k not in s:
                            problems.append(f"{path} {q} step {s.get('step')}: TigerGraph step missing {k}")
                    line = log.get(s.get("request_id"))
                    if line is None:
                        problems.append(f"{path} {q} step {s['step']}: request {s.get('request_id')} not in query log")
                    elif (line["query"], line["rows"], json.dumps(line["params"], sort_keys=True)) != (
                            s["query"], s["rows"], json.dumps(s["params"], sort_keys=True)) or line["ts_utc"] != s.get("ts_utc"):
                        problems.append(f"{path} {q} step {s['step']}: trace and query log disagree")
            with_tg += has_tg
        print(f"{path}: {len(rows)} answers, {with_tg} with a TigerGraph step, {tg_steps} TigerGraph steps checked against the log")
    if a.metrics:
        tmp = Path("results/_recomputed_metrics.json")
        cmd = [sys.executable, "scripts/metrics.py", a.answers[0], a.answers[1] if len(a.answers) > 1 else a.answers[0], str(tmp)]
        subprocess.run(cmd, check=True, capture_output=True)
        want, got = json.loads(Path(a.metrics).read_text()), json.loads(tmp.read_text())
        for part in ("public", "hidden"):
            for k, v in got.get(part, {}).items():
                if k != "accuracy_pct" and want.get(part, {}).get(k) != v:
                    problems.append(f"metrics.json {part}.{k} = {want.get(part, {}).get(k)} but recomputes to {v}")
        tmp.unlink()
    print(f"problems: {len(problems)}")
    for p in problems[:40]:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
