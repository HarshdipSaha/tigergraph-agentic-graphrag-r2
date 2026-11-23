"""Agent end-to-end on a tiny hand-written corpus with a scripted LLM (no network, no TigerGraph)."""
import pytest

from ledger.agent.pipeline import Agent
from ledger.claims import build_claims, link_records
from ledger.corpus import parse_corpus
from ledger.graph.memory import MemoryStore
from ledger.llm import FakeLLM
from ledger.model import Doc


def ev(doc_id, sport, year, season, name, fields):
    box = "\n".join(f"  {k}: {v}" for k, v in fields.items())
    return Doc(doc_id, f"{sport} at the {year} {season} Olympics – {name}", f"[Infobox Olympic event]\n{box}\n\nProse about {name}.")


DOCS = [
    ev("A1", "Rowing", 2016, "Summer", "Men's single sculls", {"gold": "Ann Oar", "goldNOC": "NZL", "nations": "30"}),
    ev("A2", "Rowing", 2020, "Summer", "Men's single sculls", {"gold": "Ann Oar", "goldNOC": "NZL", "nations": "28"}),
    ev("A3", "Rowing", 2024, "Summer", "Men's single sculls", {"gold": "Bo Scull", "goldNOC": "GER", "nations": "33"}),
    ev("A4", "Rowing", 2024, "Summer", "Women's single sculls", {"gold": "Cy Row", "goldNOC": "GER", "nations": "31"}),
    ev("A5", "Rowing", 2024, "Summer", "Women's eight", {"gold": "Di OneEm Two", "goldNOC": "ROU", "nations": "8"}),
]


@pytest.fixture()
def store():
    g = parse_corpus(DOCS)
    return MemoryStore(g, build_claims(g.sources, {}, link_records(g.sources, {}, g.events)))


def plan(*steps):
    return {"steps": [{"tool": t, "args": a} for t, a in steps]}


def test_trend_is_rendered_from_graph_rows_with_one_llm_call(store):
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "Men's single sculls", "season": "Summer",
                                           "fields": ["nations"]}))])
    a = Agent(store, llm).answer("x1", "q")
    assert a["status"] == "answered"
    assert a["answer"]["rows"][0] == {"year": 2016, "nations": 30} and a["answer"]["max_year"] == 2024
    assert a["citations"] == ["A1", "A2", "A3"]
    assert len(llm.calls) == 1
    llm_steps = [s for s in a["trace"] if "input_tokens" in s]
    assert a["input_tokens"] == sum(s["input_tokens"] for s in llm_steps)
    assert any(s["tool"] == "series_events" for s in a["trace"])


def test_step_times_do_not_double_count(store):
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "Men's single sculls", "season": "Summer",
                                           "fields": ["nations"]}))])
    a = Agent(store, llm).answer("t", "q")
    assert sum(s["ms"] for s in a["trace"]) <= a["latency_ms"] + 5
    assert [s["step"] for s in a["trace"]] == list(range(1, len(a["trace"]) + 1))


def test_missing_edition_is_partial(store):
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "Men's single sculls", "season": "Summer",
                                           "years": [2012, 2016], "fields": ["gold"]}))])
    a = Agent(store, llm).answer("x2", "q")
    assert a["status"] == "partial" and a["answer"]["not_in_corpus"] == [2012]


def test_absent_games_is_not_in_corpus_without_compose(store):
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "Men's single sculls", "season": "Summer",
                                           "years": [2032], "fields": ["gold"]}))])
    a = Agent(store, llm).answer("x3", "q")
    assert a["status"] == "not_in_corpus" and a["answer"] is None and a["citations"] == []
    assert len(llm.calls) == 1


def test_gold_tally_counts_a_team_event_once(store):
    llm = FakeLLM([plan(("medal_table", {"sport": "Rowing", "year": 2024, "season": "Summer", "colour": "gold",
                                         "group_by": "nation", "output": "ranking"}))])
    a = Agent(store, llm).answer("x4", "q")
    rows = a["answer"]["rows"]
    assert a["answer"]["count"] == 2 and rows[0]["noc"] == "GER" and rows[0]["golds"] == 2
    assert {"noc": "ROU", "golds": 1, "events": ["Women's eight"]} in rows


def test_ambiguous_event_uses_disambiguation_call(store):
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "single sculls", "season": "Summer",
                                           "years": [2024], "fields": ["gold"]})), {"choice": 1}])
    a = Agent(store, llm).answer("x5", "Who won the women's single sculls in 2024?")
    assert [c[0] for c in llm.calls] == ["plan", "choice"]
    assert a["answer"] in ("Cy Row", "Bo Scull")
    assert any(s["tool"] == "disambiguate" for s in a["trace"])


def test_unknown_sport_triggers_one_replan(store):
    llm = FakeLLM([plan(("medal_table", {"sport": "Quidditch", "year": 2024, "season": "Summer", "colour": "gold",
                                         "group_by": "nation", "output": "top"})),
                   plan(("medal_table", {"sport": "Rowing", "year": 2024, "season": "Summer", "colour": "gold",
                                         "group_by": "nation", "output": "top"}))])
    a = Agent(store, llm).answer("x6", "q")
    assert [s["tool"] for s in a["trace"] if "input_tokens" in s] == ["plan", "replan"]
    assert a["answer"] == {"noc": "GER", "golds": 2}
