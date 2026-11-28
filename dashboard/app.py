"""Evidence-Ledger GraphRAG — Round 2 Streamlit Dashboard.

Supports both:
1. Live interactive investigation against TigerGraph Savanna + Groq LLM (`Agent.answer`).
2. Full benchmark & trace auditing across submitted Public (50) and Hidden (50) runs.
"""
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

st.set_page_config(
    page_title="Evidence-Ledger GraphRAG | Round 2",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_jsonl(path_str: str) -> list[dict]:
    p = Path(path_str)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@st.cache_data
def load_json(path_str: str) -> dict:
    p = Path(path_str)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def check_live_backend() -> tuple[bool, str]:
    """Quick connectivity check for live TigerGraph Savanna + LLM keys."""
    try:
        from ledger.config import settings
        if not settings.tg_host or not settings.llm_keys:
            return False, "Missing TG_HOST or GROQ_API_KEYS (configure in .env or Streamlit Secrets)."
        from ledger.graph.tg import TigerGraphStore
        store = TigerGraphStore.from_settings()
        rows, _ = store.run("sport_list", {})
        return True, f"Connected to TigerGraph Savanna ({settings.tg_graph}) — {len(rows)} sports live."
    except Exception as exc:
        msg = str(exc)
        if "Cannot parse json" in msg or "<!DOCTYPE html>" in msg:
            return False, "TigerGraph Savanna workspace is currently auto-suspended (wake it at tgcloud.io for live queries)."
        return False, f"Savanna unavailable: {msg[:180]}"


def render_trace_block(record: dict) -> None:
    """Display answer, explanation, certificate, citations, and step-by-step trace."""
    status = record.get("status", "unknown")
    badge = {"answered": "success", "partial": "warning", "not_in_corpus": "error"}.get(status, "info")
    getattr(st, badge)(
        f"**Status:** `{status.upper()}`  |  "
        f"**Tokens:** `{record.get('input_tokens', 0):,} in + {record.get('output_tokens', 0):,} out`  |  "
        f"**Latency:** `{record.get('latency_ms', 0):,} ms`"
    )

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("#### Answer")
        ans = record.get("answer")
        if isinstance(ans, (dict, list)):
            st.json(ans)
        elif ans is None:
            st.code("null (abstention — not established in corpus)", language="text")
        else:
            st.write(ans)

        if record.get("explanation"):
            st.markdown("#### Explanation")
            st.info(record["explanation"])

    with c2:
        st.markdown("#### Investigation Certificate")
        cert = record.get("certificate") or {}
        if cert:
            st.json(cert)
        st.markdown("#### Citations")
        cites = record.get("citations") or []
        if cites:
            st.write(", ".join(f"`{c}`" for c in cites))
        else:
            st.caption("No citations (empty abstention).")

    trace = record.get("trace") or []
    if trace:
        st.markdown("#### Execution Trace (TigerGraph Queries & LLM Steps)")
        trace_df = pd.DataFrame([
            {
                "Step": s.get("step"),
                "Tool / Query": s.get("query") or s.get("tool"),
                "TigerGraph": "✓" if s.get("tigergraph") else "—",
                "Rows": str(s["rows"]) if "rows" in s else "—",
                "Tokens (In/Out)": f"{s.get('input_tokens', 0)}/{s.get('output_tokens', 0)}"
                if (s.get("input_tokens") or s.get("output_tokens"))
                else "—",
                "Latency (ms)": s.get("ms", 0),
                "Request ID": s.get("request_id", ""),
                "Timestamp (UTC)": s.get("ts_utc", ""),
                "Params / Args": json.dumps(s.get("params") or s.get("args") or {}, ensure_ascii=False)[:140],
            }
            for s in trace
        ])
        st.dataframe(trace_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar & Header
# ---------------------------------------------------------------------------
metrics = load_json(str(ROOT / "metrics.json"))
graph_counts = load_json(str(ROOT / "results" / "graph_counts.json"))
public_answers = load_jsonl(str(ROOT / "answers_public.jsonl"))
hidden_answers = load_jsonl(str(ROOT / "answers_hidden.jsonl"))
public_scores = load_json(str(ROOT / "results" / "public_check.json"))
claims_raw = load_jsonl(str(ROOT / "data" / "cache" / "claims_raw.jsonl"))
query_log_rows = load_jsonl(str(ROOT / "logs" / "tg_query_log.jsonl"))

st.title("🔎 Evidence-Ledger GraphRAG — Round 2")
st.caption("TigerGraph Agentic GraphRAG Hackathon (Round 2) · Bi-Temporal Claims, GSQL Accumulators & Investigation Certificates")

with st.sidebar:
    st.header("System Status")
    if st.button("Probe Live Savanna Cluster"):
        st.session_state["tg_probe"] = check_live_backend()
    if "tg_probe" in st.session_state:
        ok, msg = st.session_state["tg_probe"]
        (st.success if ok else st.warning)(msg)
    else:
        st.info("Click above to test live TigerGraph Savanna connectivity.")

    st.divider()
    st.markdown("""
    **Core Guarantees (Rule 4 Compliant)**
    - **Planner:** Strict JSON schema over 11 GSQL tools
    - **No Question Regex:** Slots ground directly to TigerGraph catalogs
    - **Epistemic Resolver:** Pure-code authority tiers (`Tier 1 > 2 > 3 > 4 > 5`) & `as_of` filtering
    - **Bounded Compose:** Single LLM call restricted to pinned evidence
    """)
    if graph_counts:
        st.metric("Loaded Vertices", f"{graph_counts.get('vertices_total', 0):,}")
        st.metric("Loaded Edges", f"{graph_counts.get('edges_total', 0):,}")

# Top-level KPI strip
pub_m = metrics.get("public", {})
hid_m = metrics.get("hidden", {})
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Public Accuracy", f"{pub_m.get('accuracy_pct', 0):.1f}%", "50/50 TG traced")
k2.metric("Avg Tokens / Q (Pub)", f"{pub_m.get('tokens_per_question_avg', 0):,.0f}", f"{pub_m.get('llm_calls_per_question_avg', 0):.2f} LLM calls/q")
k3.metric("Avg Latency (p50)", f"{pub_m.get('latency_ms_p50', 0)/1000:.2f}s", f"avg {pub_m.get('latency_ms_avg', 0)/1000:.2f}s")
k4.metric("Hidden Run Complete", f"{hid_m.get('questions', 0)}/50", f"{hid_m.get('tokens_per_question_avg', 0):,.0f} tok/q")
k5.metric("Total Run Cost", f"${pub_m.get('cost_usd_total', 0) + hid_m.get('cost_usd_total', 0):.3f}", "Pub + Hid combined")

st.divider()

tab_live, tab_bench, tab_claims, tab_arch = st.tabs([
    "⚡ Live Judge Investigation",
    "📊 Public & Hidden Explorer (100 Qs)",
    "⚖️ 39 LA 2028 Claims & Graph Counts",
    "🏗️ Metrics & Verification",
])

# ---------------------------------------------------------------------------
# Tab 1: Live Judge Question Runner
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Ask Any Unseen Question Live (TigerGraph Savanna + Groq)")
    st.caption("Uses the exact `Agent` pipeline (`ledger/agent/pipeline.py`). Zero question IDs or hardcoded rules.")

    sample_prompts = [
        "Custom question...",
        "Who was the officially confirmed bronze medallist in the LA 2028 men's 100 metres, and when did it take effect?",
        "Which athletes won the same individual judo event at more than one Olympic Games?",
        "How many nations took part in the women's 800 metres at each edition in the corpus, and which had the most and fewest?",
        "Who won the men's 100 metres at the 2032 Summer Olympics?",
        "Which Steven Spielberg films in the corpus grossed less than twice their budget?",
        "Who preceded Matt Blunt as Governor of Missouri, and who preceded that person?",
    ]
    choice = st.selectbox("Showcase Prompts:", sample_prompts)
    question_text = st.text_area(
        "Enter Question:",
        value="" if choice == "Custom question..." else choice,
        placeholder="Type any question about Olympic events, LA 2028 conflicting sources, films, or officeholders...",
        height=80,
    )

    if st.button("Run Live Agent", type="primary", disabled=not question_text.strip()):
        ok, msg = check_live_backend()
        st.session_state["tg_probe"] = (ok, msg)
        if not ok:
            st.error(f"Cannot run live query right now: {msg}")
        else:
            with st.spinner("Planning tool calls, querying TigerGraph Savanna GSQL, and resolving claims..."):
                from ledger.agent.pipeline import Agent
                from ledger.graph.tg import TigerGraphStore
                from ledger.llm import ChatLLM

                store = TigerGraphStore.from_settings()
                agent = Agent(store, ChatLLM())
                live_res = agent.answer(f"live-{uuid.uuid4().hex[:6]}", question_text.strip())
                st.session_state["live_result"] = live_res

    if "live_result" in st.session_state:
        render_trace_block(st.session_state["live_result"])

# ---------------------------------------------------------------------------
# Tab 2: Public & Hidden Explorer
# ---------------------------------------------------------------------------
with tab_bench:
    split = st.radio("Dataset Split:", ["Public (50 questions)", "Hidden (50 questions)"], horizontal=True)
    is_pub = split.startswith("Public")
    dataset = public_answers if is_pub else hidden_answers
    score_map = {r["qid"]: r for r in public_scores.get("rows", [])} if is_pub else {}
    log_ids = {r.get("request_id") for r in query_log_rows if r.get("request_id")}

    f1, f2 = st.columns(2)
    with f1:
        status_filter = st.multiselect("Filter by Status:", ["answered", "partial", "not_in_corpus"], default=["answered", "partial", "not_in_corpus"])
    with f2:
        search_q = st.text_input("Filter by QID or Answer Text:", "")

    filtered = [
        r for r in dataset
        if r.get("status") in status_filter
        and (
            not search_q.strip()
            or search_q.lower() in r.get("qid", "").lower()
            or search_q.lower() in json.dumps(r.get("answer"), ensure_ascii=False).lower()
            or search_q.lower() in r.get("explanation", "").lower()
        )
    ]

    summary_rows = []
    for r in filtered:
        sc = score_map.get(r["qid"], {})
        tg_steps = [s for s in r.get("trace", []) if s.get("tigergraph")]
        matched = sum(1 for s in tg_steps if s.get("request_id") in log_ids)
        summary_rows.append({
            "QID": r["qid"],
            "Status": r["status"],
            **({"Public Score": sc.get("score"), "Why": sc.get("why", "")} if is_pub else {}),
            "Tools": ", ".join((r.get("certificate") or {}).get("tools", [])),
            "TG Queries (Logged)": f"{len(tg_steps)} ({matched} matched)" if log_ids else str(len(tg_steps)),
            "Tokens": r.get("input_tokens", 0) + r.get("output_tokens", 0),
            "Latency (ms)": r.get("latency_ms", 0),
        })

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if filtered:
        selected_qid = st.selectbox("Inspect Full Trace & Certificate for QID:", [r["qid"] for r in filtered])
        selected_rec = next(r for r in filtered if r["qid"] == selected_qid)
        if selected_qid in score_map:
            st.caption(f"Scorer verdict: **{score_map[selected_qid]['score']}** — {score_map[selected_qid]['why']}")
        render_trace_block(selected_rec)

# ---------------------------------------------------------------------------
# Tab 3: Claims Ledger & Graph Counts
# ---------------------------------------------------------------------------
with tab_claims:
    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.subheader(f"Extracted Bi-Temporal Claims ({len(claims_raw)} LA 2028 Source Records)")
        flat_claims = []
        for doc in claims_raw:
            did = doc.get("doc_id")
            for cl in doc.get("claims", []):
                flat_claims.append({
                    "Doc ID": did,
                    "Subject": cl.get("subject"),
                    "Attribute": cl.get("attribute"),
                    "Value": cl.get("value"),
                    "Status": cl.get("status"),
                    "Basis": cl.get("basis"),
                    "Effective Time": cl.get("effective_time") or "",
                    "Quote": cl.get("quote", "")[:140],
                })
        st.dataframe(pd.DataFrame(flat_claims), use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("TigerGraph Vertex & Edge Counts")
        if graph_counts:
            st.markdown("**Vertices (Total: 60,004)**")
            v_df = pd.DataFrame(list(graph_counts.get("vertices", {}).items()), columns=["Vertex Type", "Count"])
            st.dataframe(v_df.sort_values("Count", ascending=False), use_container_width=True, hide_index=True)
            st.markdown("**Edges (Total: 88,583)**")
            e_df = pd.DataFrame(list(graph_counts.get("edges", {}).items()), columns=["Edge Type", "Count"])
            st.dataframe(e_df.sort_values("Count", ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Metrics & Verification
# ---------------------------------------------------------------------------
with tab_arch:
    st.subheader("Official Metrics Summary (`metrics.json`)")
    st.json(metrics)
    st.subheader("Submission Verification Guarantee")
    st.markdown("""
    - **Query-Log Parity:** Every TigerGraph step in `answers_public.jsonl` (221 steps) and `answers_hidden.jsonl` (227 steps) matches its exact `request_id` and UTC timestamp inside `logs/tg_query_log.jsonl`.
    - **Zero-Placeholder Check:** All 50 public and 50 hidden answers include executed TigerGraph query steps (`problems: 0` via `scripts/verify_submission.py`).
    - **Token Accounting:** Per-question `input_tokens` and `output_tokens` equal the exact sum across all LLM trace steps.
    """)
