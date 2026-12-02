"""Verifier checks (invented data only)."""
from ledger.agent import verify
from ledger.agent.tools import ToolOutput


def _rows_output(row_years, **args):
    o = ToolOutput("event_results", {"sport": "Rowing", "event": "Men's pair", **args}, "ok")
    o.data = {"rows": [{"year": y, "doc": f"D{y}"} for y in row_years]}
    return o


def test_scope_fix_narrows_rows_to_the_years_the_question_names():
    o = _rows_output([1992, 1996, 2000, 2004, 2008], year_from=1996)
    fix = verify.scope_fix("Who won the men's pair between 1996 and 2004?", [o])
    assert fix == (0, {"sport": "Rowing", "event": "Men's pair", "year_from": 1996, "year_to": 2004})


def test_scope_fix_leaves_explicit_years_and_single_year_questions_alone():
    assert verify.scope_fix("Who won in 1996 and 2004?", [_rows_output([1996, 2004, 2008], years=[1996, 2004])]) is None
    assert verify.scope_fix("Who has won since 1996?", [_rows_output([1996, 2000])]) is None


def test_ungrounded_flags_names_and_numbers_missing_from_evidence():
    ev = "passage [D1] Results: Tomas Lindqvist won in 3:41.20 ahead of Pavel Orsini."
    bad = verify.ungrounded("Tomas Lindqvist won in 3:41.20; Marco Bellandi was third with 3:44.05.", ev, "Who won?")
    assert bad["names"] == ["Marco Bellandi"]
    assert bad["numbers"] == ["3:44.05"]
    ok = verify.ungrounded("The Games saw Tomas Lindqvist beat Pavel Orsini by two seconds.", ev, "Who won?")
    assert ok == {"names": [], "numbers": []}


def _claims_output(verdict):
    o = ToolOutput("source_claims", {}, "ok")
    ev = [{"kind": "claim", "doc": "S1", "source": "fan post", "attribute": "stoppage_duration", "value": "9 minutes"},
          {"kind": "claim", "doc": "S2", "source": "operations log", "attribute": "stoppage_duration", "value": None}]
    o.evidence = ev
    o.data = {"event_doc": "E1", "summary": {"evidence": ev, "verdicts": {"stoppage_duration": {"verdict": verdict}}}}
    return o


def test_unconfirmed_value_is_missing_without_an_official_verdict():
    data = {"asked_values": ["what the accounts say", "what is confirmed"], "missing_values": [],
            "answer": "A fan reported a 9-minute stoppage; the log has no entry."}
    assert verify.unconfirmed(data, [_claims_output("unofficial_only")]) == ["what is confirmed"]
    assert verify.unconfirmed(data, [_claims_output("official")]) == []
    assert verify.unconfirmed({"asked_values": ["the duration"], "missing_values": [], "answer": "9 minutes"},
                              [_claims_output("unofficial_only")]) == []
    assert verify.unconfirmed({**data, "answer": "Nothing about it."}, [_claims_output("unofficial_only")]) == []


def test_claim_citations_add_records_stating_the_answered_value_and_copied_sources():
    o = ToolOutput("source_claims", {}, "ok")
    o.evidence = [
        {"kind": "claim", "doc": "S1", "source": "registration list", "attribute": "registered_entries", "value": "36"},
        {"kind": "claim", "doc": "S2", "source": "jury", "attribute": "competitors_started", "value": "34"},
        {"kind": "claim", "doc": "S3", "source": "blog", "attribute": "rank_3", "value": "Ilse Varga", "copy_of": ["S4"]},
        {"kind": "claim", "doc": "S4", "source": "scoreboard", "attribute": "rank_3", "value": "Ilse Varga"},
        {"kind": "claim", "doc": "E1", "source": "event article", "attribute": "competitors_started", "value": "34"},
    ]
    o.data = {"event_doc": "E1"}
    cites = verify.claim_citations([o], "36 entries were registered and 34 athletes started.", "", ["S2"])
    assert cites == ["S2", "S1", "E1"]
    assert verify.claim_citations([o], "No.", "", ["S3"]) == ["S3", "S4"]
