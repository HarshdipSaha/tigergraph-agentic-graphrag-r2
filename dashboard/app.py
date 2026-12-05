"""Streamlit console for the Evidence Ledger benchmark and live investigations."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.charts import CHART_CONFIG, GRAPH_CONFIG, benchmark_chart, trace_graph
from dashboard.live import SavannaConfigurationError, savanna_message, wait_for_savanna

st.set_page_config(page_title="Evidence Ledger | GraphRAG", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'dashboard/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

MODELS = ("GPT-OSS 120B", "Gemini 3.5 Flash")
STATUSES = ("answered", "partial", "not_in_corpus")
REPO = "https://github.com/HarshdipSaha/tigergraph-agentic-graphrag-r2"


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def archive(model: str) -> tuple[Path, Path, Path, Path]:
    if model == MODELS[1]:
        gemini = ROOT / "results/gemini"
        return gemini, gemini, gemini / "public_check.json", gemini / "tg_query_log.jsonl"
    return ROOT, ROOT / "results/baselines", ROOT / "results/public_check.json", ROOT / "logs/tg_query_log.jsonl"


def query_audit(dataset: list[dict], log: dict) -> tuple[int, int]:
    steps = [step for row in dataset for step in row["trace"] if step.get("tigergraph")]
    fields = ("query", "rows", "params", "ts_utc")
    matched = sum(
        all(log[step["request_id"]].get(field) == step.get(field) for field in fields)
        for step in steps if step.get("request_id") in log
    )
    return matched, len(steps)


def render_record(record: dict) -> None:
    st.caption(
        f"{record['qid']}  /  {record['status'].replace('_', ' ')}  /  "
        f"{record['input_tokens'] + record['output_tokens']:,} tokens  /  {record['latency_ms'] / 1000:.2f} s"
    )
    st.subheader("Answer")
    answer = record.get("answer")
    if isinstance(answer, (dict, list)):
        st.json(answer)
    else:
        st.write(answer if answer is not None else "No answer was established in the corpus.")
    if record.get("explanation"):
        st.write(record["explanation"])

    left, right = st.columns(2)
    with left:
        st.markdown("**Cited documents**")
        if record.get("citations"):
            st.code("\n".join(record["citations"]), language="text")
        else:
            st.caption("No cited documents.")
    with right:
        if record.get("certificate"):
            with st.expander("Investigation certificate"):
                st.json(record["certificate"])

    with st.expander("Execution trace"):
        st.dataframe(pd.DataFrame([
            {
                "Step": step.get("step"), "Tool / query": step.get("query") or step.get("tool"),
                "TigerGraph": bool(step.get("tigergraph")), "Rows": step.get("rows"),
                "Input tokens": step.get("input_tokens"), "Output tokens": step.get("output_tokens"),
                "Latency (ms)": step.get("ms"), "Request ID": step.get("request_id", ""),
                "Timestamp (UTC)": step.get("ts_utc", ""),
                "Parameters": json.dumps(step.get("params") or step.get("args") or {}, ensure_ascii=False),
            }
            for step in record.get("trace", [])
        ]), use_container_width=True, hide_index=True)


def render_benchmark() -> None:
    st.subheader("Pipeline benchmark")
    st.caption("50 public questions on live TigerGraph Savanna. Each comparison uses one model for all 3 pipelines.")
    model = st.radio("Model", MODELS, horizontal=True, key="benchmark_model")
    base, baselines, _, _ = archive(model)
    metrics = load_json(base / "metrics.json")
    baseline_rows = [
        ("Vector RAG", load_json(baselines / "rag_metrics.json")),
        ("1-hop GraphRAG", load_json(baselines / "graphrag_metrics.json")),
        ("Evidence Ledger", metrics["public"]),
    ]
    rows = [
        {
            "Pipeline": label, "Public score (%)": data["accuracy_pct"],
            "Tokens / question": data["tokens_per_question_avg"], "Mean time (s)": data["latency_ms_avg"] / 1000,
        }
        for label, data in baseline_rows
    ]
    scales = {
        "Public score": ("Public score (%)", "Fact-level score (%)", "%", 1),
        "Mean time": ("Mean time (s)", "Seconds per question", " s", 2),
        "Tokens": ("Tokens / question", "Tokens per question", "", 1),
    }
    choice = st.radio("Measure", scales.keys(), horizontal=True)
    st.plotly_chart(benchmark_chart(rows, *scales[choice]), use_container_width=True,
                    config=CHART_CONFIG, theme=None)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
        "Public score (%)": st.column_config.NumberColumn(format="%.1f%%"),
        "Tokens / question": st.column_config.NumberColumn(format="%.1f"),
        "Mean time (s)": st.column_config.NumberColumn(format="%.2f"),
    })
    public, hidden = metrics["public"], metrics["hidden"]
    st.caption(
        f"Agentic p50 / p95 · Public {public['latency_ms_p50']/1000:.2f} / "
        f"{public['latency_ms_p95']/1000:.2f} s · Hidden {hidden['latency_ms_p50']/1000:.2f} / "
        f"{hidden['latency_ms_p95']/1000:.2f} s. Hidden labels are unavailable."
    )
    st.markdown(f"[Benchmark report]({REPO}/blob/main/docs/RESULTS_REPORT.md)")


def render_archive() -> None:
    st.subheader("Recorded investigations")
    model = st.radio("Archive model", MODELS, horizontal=True)
    split = st.radio("Dataset", ("Public", "Hidden"), horizontal=True)
    base, _, scorer, log_path = archive(model)
    dataset = load_jsonl(base / f"answers_{split.lower()}.jsonl")
    log = {row["request_id"]: row for row in load_jsonl(log_path)}
    scores = {row["qid"]: row for row in load_json(scorer)["rows"]} if split == "Public" else {}
    matched, total = query_audit(dataset, log)
    st.caption(f"{len(dataset)} recorded answers · {matched}/{total} TigerGraph query steps match the saved log.")
    left, right = st.columns(2)
    with left:
        statuses = st.multiselect("Answer status", STATUSES, default=STATUSES)
    with right:
        search = st.text_input("Find an ID or answer").strip().casefold()
    filtered = [
        row for row in dataset if row["status"] in statuses and search in " ".join((
            row["qid"], row.get("question") or "", str(row.get("answer") or ""), row.get("explanation") or "",
        )).casefold()
    ]
    if not filtered:
        st.info("No investigations match those filters.")
        return
    by_qid = {row["qid"]: row for row in filtered}
    qid = st.selectbox("Investigation", by_qid)
    record = by_qid[qid]
    if qid in scores:
        st.caption(f"Public scorer · {scores[qid]['score']:.2f} · {scores[qid]['why']}")
    spatial = st.radio("Trace view", ("2D", "3D"), horizontal=True, key="archive_trace") == "3D"
    st.plotly_chart(trace_graph(record, spatial=spatial, height=290), use_container_width=True,
                    config=GRAPH_CONFIG, theme=None)
    if len(record.get("citations") or []) > 12:
        st.caption("The graph shows the first 12 citations. The full list is below.")
    render_record(record)


def render_claims() -> None:
    claims = load_jsonl(ROOT / "data/cache/claims_raw.jsonl")
    counts = load_json(ROOT / "results/graph_counts.json")
    st.subheader("Source claims")
    st.caption(f"{len(claims)} source records from the synthetic LA 2028 corpus.")
    st.dataframe(pd.DataFrame([
        {
            "Document": doc["doc_id"], "Subject": claim.get("subject"), "Attribute": claim.get("attribute"),
            "Value": claim.get("value"), "Status": claim.get("status"), "Basis": claim.get("basis"),
            "Effective time": claim.get("effective_time"), "Quote": claim.get("quote"),
        }
        for doc in claims for claim in doc.get("claims", [])
    ]), use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    for panel, field in ((left, "vertices"), (right, "edges")):
        with panel:
            st.markdown(f"**{counts[field + '_total']:,} {field}**")
            frame = pd.DataFrame(counts[field].items(), columns=["Type", "Count"])
            st.dataframe(frame.sort_values("Count", ascending=False), hide_index=True, use_container_width=True)


def live_store():
    from ledger.config import settings
    from ledger.graph.tg import TigerGraphStore

    if not settings.tg_host:
        raise SavannaConfigurationError()
    return TigerGraphStore.from_settings()


def render_live() -> None:
    st.subheader("Live investigation")
    st.caption("Run the agent against TigerGraph Savanna. The app retries temporary Savanna startup errors.")
    if st.button("Check Savanna connection"):
        try:
            with st.spinner("Connecting to Savanna and checking the sport catalog…"):
                rows, _ = wait_for_savanna(lambda: live_store().run("sport_list", {}), phase="connection probe")
            st.session_state["live_probe"] = (True, f"Savanna connected. {len(rows)} sports available.")
        except Exception as exc:
            st.session_state["live_probe"] = (False, savanna_message(exc))
    probe_slot = st.empty()
    samples = (
        "Custom question",
        "Who was the officially confirmed bronze medallist in the LA 2028 men's 100 metres, and when did it take effect?",
        "Which athletes won the same individual judo event at more than one Olympic Games?",
        "How many nations took part in the women's 800 metres at each edition in the corpus?",
        "Who won the men's 100 metres at the 2032 Summer Olympics?",
        "Which Steven Spielberg films in the corpus grossed less than twice their budget?",
        "Who preceded Matt Blunt as Governor of Missouri, and who preceded that person?",
    )
    sample = st.selectbox("Example question", samples)
    question = st.text_area("Question", value="" if sample == samples[0] else sample, height=86).strip()
    if st.button("Run investigation", type="primary", disabled=not question):
        from ledger.agent.pipeline import Agent
        from ledger.llm import LLMError, make_llm

        st.session_state.pop("live_result", None)
        try:
            with st.spinner("Querying TigerGraph and checking the evidence…"):
                llm = make_llm()

                def warm_agent():
                    candidate = Agent(live_store(), llm)
                    candidate.warm()
                    return candidate

                agent = wait_for_savanna(warm_agent, phase="investigation startup catalogs")
                st.session_state.pop("live_probe", None)
                result = agent.answer(f"live-{uuid.uuid4().hex[:6]}", question)
                if any(step["tool"] == "error" for step in result["trace"]):
                    st.error("The live investigation stopped before producing an answer. Try the question again.")
                else:
                    st.session_state["live_result"] = result
        except LLMError:
            st.error("The model provider is unavailable. The recorded investigations remain available in Trace explorer.")
        except Exception as exc:
            st.warning(savanna_message(exc))
    if probe := st.session_state.get("live_probe"):
        (probe_slot.success if probe[0] else probe_slot.warning)(probe[1])
    if result := st.session_state.get("live_result"):
        render_record(result)


metrics = load_json(ROOT / "metrics.json")["public"]
hero_trace = next(row for row in load_jsonl(ROOT / "answers_public.jsonl") if row["qid"] == "r2-pub-041")
st.markdown(f"""
<nav class="ledger-nav" aria-label="Project links">
    <strong>TIGERGRAPH / ROUND 2</strong>
    <div><a href="{REPO}" target="_blank" rel="noopener noreferrer">Source on GitHub</a>
    <span> &nbsp;/&nbsp; </span><a href="https://dev.to/harshdipsaha/the-blog-said-3rd-the-jury-said-4th-what-should-rag-return-54f7" target="_blank" rel="noopener noreferrer">Build notes</a></div>
</nav>
""", unsafe_allow_html=True)
intro, graph = st.columns([1, 1.22], gap="large")
with intro:
    st.markdown("""
<div class="ledger-hero">
    <h1>Evidence Ledger<br><em>GraphRAG</em></h1>
    <p>Compare 3 retrieval pipelines, replay the queries behind an answer, or run your own investigation on TigerGraph.</p>
</div>
""", unsafe_allow_html=True)
    st.markdown(f"""
<div class="ledger-stats">
    <div class="ledger-stat"><strong>{metrics['accuracy_pct']:.1f}%</strong><span>Public score</span></div>
    <div class="ledger-stat"><strong>{metrics['latency_ms_avg']/1000:.2f} s</strong><span>Mean latency</span></div>
    <div class="ledger-stat"><strong>{metrics['tokens_per_question_avg']:,.1f}</strong><span>Tokens / question</span></div>
</div>
""", unsafe_allow_html=True)
    st.caption("GPT-OSS 120B · 50 public questions")
with graph:
    spatial = st.radio("Featured trace view", ("3D", "2D"), horizontal=True, label_visibility="collapsed") == "3D"
    st.markdown('<p class="ledger-graph-label">RECORDED TRACE / LA 2028 PHOTO FINISH</p>', unsafe_allow_html=True)
    st.plotly_chart(trace_graph(hero_trace, spatial=spatial, height=310), use_container_width=True,
                    config=GRAPH_CONFIG, theme=None)
    st.caption("Hover for query names and citations. Drag in 3D to rotate.")

benchmark, exploration, claims, live = st.tabs(("Benchmark", "Trace explorer", "Source ledger", "Live investigation"))
with benchmark:
    render_benchmark()
with exploration:
    render_archive()
with claims:
    render_claims()
with live:
    render_live()
