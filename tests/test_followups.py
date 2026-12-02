"""Generic behaviours: name aliases, empty infobox values, sentence-form answers. All names are invented."""
from ledger.agent.pipeline import Agent
from ledger.corpus import parse_corpus
from ledger.graph.memory import MemoryStore
from ledger.llm import FakeLLM
from ledger.model import Doc

from test_agent import DOCS, ev, plan

OFFICE = Doc("P1", "Ada R. Quill", "[Infobox officeholder]\n  name: Ada Quill\n  order: 3rd Governor of Nowhere\n  term_start: January 1, 2001\n  term_end: January 1, 2005\n  predecessor: Bo Reed\n  successor: Bo Reed\n\nProse.")


def make(*docs):
    return MemoryStore(parse_corpus(list(docs)), [])


def test_officeholder_found_by_article_title_and_infobox_name():
    s = make(OFFICE)
    for name in ("Ada R. Quill", "Ada Quill"):
        assert [r["doc"] for r in s.q_office_terms(person=name)] == ["P1"]
    assert s.q_office_terms(person="Quill Ada Reed") == []


def test_empty_infobox_value_is_read_from_text_not_answered_null():
    s = make(ev("B1", "Rowing", 2024, "Summer", "Men's single sculls", {"gold": "Ann Oar", "goldNOC": "NZL"}))
    llm = FakeLLM([plan(("event_results", {"sport": "Rowing", "event": "Men's single sculls", "year": 2024,
                                           "season": "Summer", "fields": ["competitors"]})),
                   {"asked_values": ["competitors"], "missing_values": ["competitors"], "official_record": None,
                    "status": "not_in_corpus", "answer": None, "explanation": "Not stated.", "citations": []}])
    a = Agent(s, llm).answer("e1", "q")
    assert [c[0] for c in llm.calls] == ["plan", "answer"]
    assert a["status"] == "not_in_corpus" and a["answer"] is None


def test_sentence_form_sends_rows_to_compose():
    s = make(*DOCS)
    step = plan(("athlete_medals", {"athlete": "Ann Oar", "colour": "gold"}))
    llm = FakeLLM([{**step, "answer_form": "sentence"},
                   {"asked_values": ["repeat win"], "missing_values": [], "official_record": None,
                    "status": "answered", "answer": "Yes, in 2020.", "explanation": "Two golds.", "citations": ["A2", "ZZ"]}])
    a = Agent(s, llm).answer("s1", "q")
    assert a["answer"] == "Yes, in 2020." and a["citations"] == ["A2"]
