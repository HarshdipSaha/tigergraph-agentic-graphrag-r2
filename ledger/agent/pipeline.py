"""Answer one question: plan -> execute tools (TigerGraph) -> one replan if grounding failed -> hybrid text search if
no subject could be grounded -> render or compose -> verify (code) -> at most one repair round.

The trace is appended as steps happen (never reconstructed): every installed-query call arrives through the
Traced store's callback, every LLM call through `record_llm`. Answer token totals are the sum of LLM steps.
"""
from __future__ import annotations

import time
from typing import Any, Optional

from ledger.agent import verify
from ledger.agent.compose import _evidence_text, compose, derive_status
from ledger.agent.planner import make_plan
from ledger.agent.render import render
from ledger.agent.tools import STRUCTURED, TOOLS, Ctx, ToolOutput
from ledger.graph.store import Traced
from ledger.llm import LLMError

REPLAN_CODES = {"no_sport", "no_event", "no_athlete", "no_person", "no_games", "no_filter"}
NAME_CODES = {"no_athlete", "no_person", "no_film", "no_text", "no_filter"}   # a named subject not found -> read text
MAX_STEPS = 4


class Agent:
    def __init__(self, store, llm):
        self.store, self.llm = store, llm
        self.catalog: Optional[dict] = None
        self.catalog_steps: list[dict] = []

    def warm(self) -> None:
        """Read the sport and Games catalogs once per run (two installed queries, logged like every other call)."""
        steps: list[dict] = []
        db = Traced(self.store, steps.append)
        self.catalog = {"sports": db.sport_list(), "games": db.games_list()}
        self.catalog_steps = steps

    def answer(self, qid: str, question: str) -> dict:
        t0 = time.monotonic()
        trace: list[dict] = []

        def add(step: dict) -> None:
            step = {"step": len(trace) + 1, **step}
            trace.append(step)

        def record_llm(tool: str, r: Any) -> None:
            add({"tool": tool, "tigergraph": False, "model": r.model, "input_tokens": r.input_tokens,
                 "output_tokens": r.output_tokens, "ms": r.ms,
                 **({"cost_usd": r.cost_usd} if getattr(r, "cost_usd", None) is not None else {})})

        db = Traced(self.store, add)
        ctx = Ctx(db, self.llm, question, record_llm, self.catalog)
        ctx.trace = trace
        if self.catalog is not None:
            add({"tool": "catalog_cache", "tigergraph": False, "ms": 0,
                 "detail": "sport/Games catalogs read once at run start",
                 "request_ids": [x.get("request_id") for x in self.catalog_steps if x.get("request_id")]})
        status, answer, explanation, citations = "not_in_corpus", None, "", []
        outputs: list[ToolOutput] = []
        error: Optional[str] = None
        form = "rows"
        try:
            catalog = {"sports": ctx.sports(), "games": ctx.games()}
            r = make_plan(self.llm, question, catalog)
            record_llm("plan", r)
            form = r.data.get("answer_form") or "rows"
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
                    outputs, form = outputs2, r2.data.get("answer_form") or form
            fix = verify.scope_fix(question, outputs)
            if fix:
                # repair round: the rows cover editions outside the years the question names
                i, args = fix
                add({"tool": "verify", "tigergraph": False, "ms": 0, "check": "scope", "result": "repair",
                     "detail": f"rows outside {args['year_from']}-{args['year_to']}; re-run with that range"})
                o = self._run(ctx, [{"tool": outputs[i].tool, "args": args}], add, trace)
                if o and o[0].status != "not_found":
                    outputs = outputs[:i] + o + outputs[i + 1:]
            status, answer, explanation, citations = self._finish(ctx, question, outputs, add, record_llm, form)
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

    def _finish(self, ctx: Ctx, question: str, outputs: list[ToolOutput], add, record_llm, form: str = "rows"):
        if not outputs:
            return "not_in_corpus", None, "The planner found nothing in the graph to look up.", []
        # rows are rendered as they are only when they are the answer and actually hold the asked values
        direct = lambda o: o.tool in STRUCTURED and o.status != "no_value" and not (form == "sentence" and o.status != "not_found")
        structured = [o for o in outputs if direct(o)]
        prose = [o for o in outputs if not direct(o)]
        if not prose and len(structured) == 1 and not (structured[0].status == "not_found" and structured[0].evidence):
            t = time.monotonic()
            rd = render(structured[0])
            add({"tool": "render", "tigergraph": False, "ms": int((time.monotonic() - t) * 1000)})
            return rd.status, rd.answer, rd.explanation, rd.citations
        if all(o.status == "not_found" for o in outputs) and not any(o.evidence for o in outputs):
            codes = {p["code"] for o in outputs for p in o.problems}
            if codes & NAME_CODES:
                # a named subject has no structured record: search the text before abstaining
                phrases = [p.get("slot") for o in outputs for p in o.problems if p["code"] in NAME_CODES and p.get("slot")]
                hy = self._run(ctx, [{"tool": "text_search", "args": {"phrases": phrases}}], add, ctx.trace)
                if hy and hy[0].evidence:
                    outputs = outputs + hy
            if not any(o.evidence for o in outputs):
                probs = "; ".join(f"{p['code']}({p.get('slot') or p.get('years') or ''})" for o in outputs for p in o.problems)
                return "not_in_corpus", None, f"Nothing in the graph matches what the question asks for [{probs}].", []
        data, r = compose(self.llm, question, outputs)
        record_llm("compose", r)
        bad = verify.ungrounded(data.get("answer"), _evidence_text(outputs), question) if data.get("answer") else {}
        if bad and (bad["names"] or bad["numbers"]):
            add({"tool": "verify", "tigergraph": False, "ms": 0, "check": "grounding", "result": "repair", **bad})
            note = ("A checker found these items in your previous answer that occur nowhere in the evidence: "
                    + ", ".join(bad["names"] + bad["numbers"]) + ". Remove or correct them; keep a number only if you "
                    "computed it from evidence values, and then say how.")
            data2, r2 = compose(self.llm, question, outputs, note=note)
            record_llm("compose_repair", r2)
            data = data2
        else:
            add({"tool": "verify", "tigergraph": False, "ms": 0, "check": "grounding", "result": "pass"})
        extra = verify.unconfirmed(data, outputs)
        if extra:
            data["missing_values"] = list(data.get("missing_values") or []) + extra
            new = derive_status(data)
            add({"tool": "verify", "tigergraph": False, "ms": 0, "check": "confirmed", "result": f"{data['status']}->{new}",
                 "detail": "asked for an official/confirmed value; the resolver found no official record of it"})
            data["status"] = new
            if new == "not_in_corpus":
                data["answer"] = None
        cites = verify.claim_citations(outputs, data.get("answer"), data.get("explanation", ""), data["citations"])
        if len(cites) > len(data["citations"]):
            add({"tool": "verify", "tigergraph": False, "ms": 0, "check": "citations", "result": "linked",
                 "added": cites[len(data["citations"]):]})
        add({"tool": "status_check", "tigergraph": False, "ms": 0, "asked_values": (data.get("asked_values") or [])[:6],
             "missing_values": (data.get("missing_values") or [])[:6], "status": data["status"]})
        return data["status"], data["answer"], data["explanation"], cites

    @staticmethod
    def _certificate(outputs: list[ToolOutput], status: str) -> dict:
        certs = [o.certificate for o in outputs if o.certificate]
        bound = sum(c["structural_bound"] for c in certs) if certs else 0
        seen = sum(c["evidence_set_size"] for c in certs) if certs else 0
        return {"structural_bound": bound, "evidence_set_size": seen,
                "completeness_check": "pass" if certs and bound == seen else ("n/a" if not certs else "bounded_by_request"),
                "tools": [o.tool for o in outputs], "status": status}
