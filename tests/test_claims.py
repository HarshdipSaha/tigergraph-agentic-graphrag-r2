from ledger.claims import build_claims, link_records
from ledger.model import Event, Medal, ResultRow, SourceRecord


def ev(doc_id, sport, name, venue, medals, results=()):
    return Event(doc_id, f"{sport} at the 2028 Summer Olympics – {name}", sport, name, 2028, "Summer", venue=venue,
                 synthetic=True, medals=[Medal(c, 1, a, n) for c, a, n in medals],
                 results=[ResultRow(str(i + 1), a, n, "") for i, (a, n) in enumerate(results)])


EVENTS = [
    ev("E100", "Athletics", "Men's 100 metres", "Coliseum", [("gold", "Ann Fast", "AAA"), ("bronze", "Cy Third", "CCC")],
       [("Ann Fast", "AAA"), ("Bo Second", "BBB"), ("Cy Third", "CCC"), ("Di Fourth", "DDD"), ("Ed Ninth", "EEE")]),
    ev("E10K", "Athletics", "Men's 10,000 metres", "Coliseum", [("gold", "Ed Ninth", "EEE")]),
    ev("EOMN", "Cycling", "Women's omnium", "Carson Velodrome", [("gold", "Fay Rider", "FFF")]),
]


def rec(doc_id, title, descriptor, tier, epoch, body):
    return SourceRecord(doc_id, title, descriptor, tier, "x", "2028-07-23T21:00:00-07:00", epoch, body)


def test_linking_prefers_medallist_and_phrase_over_results_only_names():
    recs = [rec("S1", "Split memo", "coaching memo", 5, 100, "Our model puts Ed Ninth through 9,000 metres; 10,000 m race."),
            rec("S2", "Board capture", "Venue scoreboard operator", 3, 50, "Displayed order: 1 Ann Fast, 3 Di Fourth."),
            rec("S3", "Tourism page", "Third-party tourism website", 4, 200, "Catch the women's omnium at Long Beach Arena!")]
    links = link_records(recs, {}, EVENTS)
    assert links == {"S1": ["E10K"], "S2": ["E100"], "S3": ["EOMN"]}


def test_echo_inherits_link_through_shared_value():
    recs = [rec("S1", "Schedule", "official schedule", 2, 10, "Men's 100 metres final: 15 July 2028, 18:30 PDT."),
            rec("S2", "Fan blog", "Fan schedule blog", 5, 20, "The evening race was pushed back; it said 15 July 18:30.")]
    raw = {"S1": [{"value": "15 July 2028, 18:30 PDT"}], "S2": [{"value": "15 July 18:30"}]}
    assert link_records(recs, raw, EVENTS)["S2"] == ["E100"]


def _raw(attr, value, status="official_record", basis="reported"):
    return {"subject": "x", "event_text": None, "attribute": attr, "value": value, "population": None,
            "status": status, "basis": basis, "effective_time": None, "refers_to_time": None, "quote": "q"}


def test_reprint_is_derived_and_decision_supersedes_provisional():
    recs = [rec("BOARD", "b", "scoreboard", 3, 100, ""), rec("JURY", "j", "jury (signed)", 1, 200, ""),
            rec("BLOG", "g", "blog", 5, 300, "")]
    raw = {"BOARD": [_raw("rank_3", "Di Fourth", "provisional")], "JURY": [_raw("rank_3", "Cy Third (CCC)", "decision")],
           "BLOG": [_raw("bronze", "Di Fourth", "secondary_report")]}
    claims = {c.source_doc: c for c in build_claims(recs, raw, {"BOARD": ["E100"], "JURY": ["E100"], "BLOG": ["E100"]})}
    assert claims["BLOG"].derived_from == ["BOARD#0"]
    assert claims["JURY"].supersedes == ["BOARD#0"]
    assert claims["JURY"].derived_from == []


def test_superset_register_does_not_supersede_partial_feed():
    recs = [rec("FEED", "f", "legacy feed", 4, 100, ""), rec("REG", "r", "certified register", 1, 50, "")]
    raw = {"FEED": [_raw("bronze", "Cy Third")], "REG": [_raw("bronze", "Cy Third (CCC)"), _raw("bronze", "Di Fourth (DDD)")]}
    claims = build_claims(recs, raw, {"FEED": ["E100"], "REG": ["E100"]})
    assert all(not c.supersedes for c in claims)
    assert next(c for c in claims if c.source_doc == "FEED").derived_from == ["REG#0"]


def test_every_corpus_source_record_links_to_an_la28_event(corpus_graph):
    import json
    from pathlib import Path
    cache = Path(__file__).resolve().parent.parent / "data" / "cache" / "claims_raw.jsonl"
    if not cache.exists():
        import pytest
        pytest.skip("claim cache not built")
    raw = {json.loads(l)["doc_id"]: json.loads(l)["claims"] for l in cache.read_text(encoding="utf-8").splitlines()}
    links = link_records(corpus_graph.sources, raw, corpus_graph.events)
    assert all(links[s.doc_id] for s in corpus_graph.sources)
