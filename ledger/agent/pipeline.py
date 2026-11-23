"""Answer one question: plan -> execute tools (TigerGraph) -> one replan if grounding failed -> render or compose.

The trace is appended as steps happen (never reconstructed): every installed-query call arrives through the
Traced store's callback, every LLM call through `record_llm`. Answer token totals are the sum of LLM steps.
"""
from __future__ import annotations

import time
from typing import Any, Optional

from ledger.agent.compose import compose
from ledger.agent.planner import make_plan
from ledger.agent.render import render
from ledger.agent.tools import STRUCTURED, TOOLS, Ctx, ToolOutput
from ledger.graph.store import Traced
from ledger.llm import LLMError

REPLAN_CODES = {"no_sport", "no_event", "no_athlete", "no_person", "no_games", "no_filter"}
MAX_STEPS = 4


class Agent:
    def __init__(self, store, llm):
        self.store, self.llm = store, llm

    def answer(self, qid: str, question: str) -> dict:
        t0 = time.monotonic()
        trace: list[dict] = []

        def add(step: dict) -> None:
            step = {"step": len(trace) + 1, **step}
            trace.append(step)

        def record_llm(tool: str, r: Any) -> None:
            add({"tool": tool, "tigergraph": False, "model": r.model, "input_tokens": r.input_tokens,
                 "output_tokens": r.output_tokens, "ms": r.ms})

        db = Traced(self.store, add)
        ctx = Ctx(db, self.llm, question, record_llm)
        status, answer, explanation, citations = "not_in_corpus", None, "", []
        outputs: list[ToolOutput] = []
        error: Optional[str] = None
        try:
            catalog = {"sports": ctx.sports(), "games": ctx.games()}
            r = make_plan(self.llm, question, catalog)
            record_llm("plan", r)
            outputs = self._run(ctx, r.data.get("steps") or [], add, trace)
            problems = [p for o in outputs for p in o.problems if p["code"] in REPLAN_CODES]
            useful = [o for o in outputs if o.status != "not_found" or o.evidence]
            if problems and useful:
                # side steps that failed to ground add nothing; keep the steps that found data
                outputs, problems = useful, []
            if problems:
                obs = {"problems": problems[:4], "tools_run": [{"tool": o.tool, "args": o.args, "status": o.status} for o in outputs]}
                r2 = make_plan(self.llm, question, catalog, observation=obs)
                record_llm("replan", r2)
                outputs2 = self._run(ctx, r2.data.get("steps") or [], add, trace)
                if any(o.status != "not_found" for o in outputs2) or not any(o.status != "not_found" for o in outputs):
                    outputs = outputs2
            status, answer, explanation, citations = self._finish(ctx, question, outputs, add, record_llm)
        except LLMError as e:
            error = f"llm_error: {e}"
        except Exception as e:  # a crash is reported as such, never as an invented answer
            error = f"error: {type(e).__name__}: {e}"
        if error:
            status, answer, explanation, citations = "not_in_corpus", None, f"System error, no answer produced ({error}).", []
            add({"tool": "error", "tigergraph": False, "ms": 0, "detail": error[:300]})
        cert = self._certificate(outputs, status)
        latency = int((time.monotonic() - t0) * 1000)
        return {
            "qid": qid, "status": status, "answer": answer, "explanation": explanation, "citations": citations,
            "input_tokens": sum(s.get("input_tokens", 0) for s in trace),
            "output_tokens": sum(s.get("output_tokens", 0) for s in trace),
            "latency_ms": latency, "trace": trace, "certificate": cert,
        }

    def _run(self, ctx: Ctx, steps: list[dict], add, trace: list[dict]) -> list[ToolOutput]:
        outs = []
        for s in steps[:MAX_STEPS]:
            tool = TOOLS.get(s.get("tool"))
            if tool is None:
                continue
            t = time.monotonic()
            before = len(trace)
            o = tool(ctx, dict(s.get("args") or {}))
            total = int((time.monotonic() - t) * 1000)
            nested = sum(x.get("ms", 0) for x in trace[before:])   # graph and LLM calls already have their own steps
            add({"tool": f"tool:{o.tool}", "tigergraph": False, "ms": max(0, total - nested),
                 "args": {k: v for k, v in o.args.items() if v not in (None, "", [])}, "status": o.status,
                 **({"problems": [p["code"] for p in o.problems]} if o.problems else {})})
            outs.append(o)
        return outs

    def _finish(self, ctx: Ctx, question: str, outputs: list[ToolOutput], add, record_llm):
        if not outputs:
            return "not_in_corpus", None, "The planner found nothing in the graph to look up.", []
        structured = [o for o in outputs if o.tool in STRUCTURED]
        prose = [o for o in outputs if o.tool not in STRUCTURED]
        if not prose and len(structured) == 1 and not (structured[0].status == "not_found" and structured[0].evidence):
            t = time.monotonic()
            rd = render(structured[0])
            add({"tool": "render", "tigergraph": False, "ms": int((time.monotonic() - t) * 1000)})
            return rd.status, rd.answer, rd.explanation, rd.citations
        if all(o.status == "not_found" for o in outputs) and not any(o.evidence for o in outputs):
            probs = "; ".join(f"{p['code']}({p.get('slot') or p.get('years') or ''})" for o in outputs for p in o.problems)
            return "not_in_corpus", None, f"Nothing in the graph matches what the question asks for [{probs}].", []
        data, r = compose(self.llm, question, outputs)
        record_llm("compose", r)
        add({"tool": "status_check", "tigergraph": False, "ms": 0, "asked_values": (data.get("asked_values") or [])[:6],
             "missing_values": (data.get("missing_values") or [])[:6], "status": data["status"]})
        return data["status"], data["answer"], data["explanation"], data["citations"]

    @staticmethod
    def _certificate(outputs: list[ToolOutput], status: str) -> dict:
        certs = [o.certificate for o in outputs if o.certificate]
        bound = sum(c["structural_bound"] for c in certs) if certs else 0
        seen = sum(c["evidence_set_size"] for c in certs) if certs else 0
        return {"structural_bound": bound, "evidence_set_size": seen,
                "completeness_check": "pass" if certs and bound == seen else ("n/a" if not certs else "bounded_by_request"),
                "tools": [o.tool for o in outputs], "status": status}
