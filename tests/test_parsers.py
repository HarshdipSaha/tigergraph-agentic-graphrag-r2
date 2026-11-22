from ledger.model import Doc
from ledger.parse.film import film_from_doc, parse_money
from ledger.parse.mentions import mentions_from_doc
from ledger.parse.office import terms_from_doc
from ledger.parse.olympic import event_from_doc, split_members
from ledger.parse.source import authority_of, source_from_doc


def ev_doc(title, fields, prose="Prose."):
    box = "\n".join(f"  {k}: {v}" for k, v in fields.items())
    return Doc("QX", title, f"[Infobox Olympic event]\n{box}\n\n{prose}")


def test_second_bronze_and_noc_spellings():
    e = event_from_doc(ev_doc("Judo at the 2012 Summer Olympics – Men's 60 kg", {
        "gold": "A One", "goldNOC": "RUS", "silver": "B Two", "silverNOC": "UZB",
        "bronze": "C Three", "bronzeNOC": "JPN", "bronze2": "D Four", "bronze2NOC": "FRA", "nations": "33"}))
    assert [(m.colour, m.slot, m.athlete, m.noc) for m in e.medals] == [
        ("gold", 1, "A One", "RUS"), ("silver", 1, "B Two", "UZB"), ("bronze", 1, "C Three", "JPN"),
        ("bronze", 2, "D Four", "FRA")]
    assert e.nations == 33 and e.sport == "Judo" and e.year == 2012 and e.event_name == "Men's 60 kg"


def test_missing_nations_is_none_not_zero():
    e = event_from_doc(ev_doc("Athletics at the 2024 Summer Olympics – Men's decathlon", {"gold": "X Y"}))
    assert e.nations is None and e.competitors is None


def test_team_members_split_without_separator():
    assert split_members("Kim Je-deokKim Woo-jinLee Woo-seok") == ["Kim Je-deok", "Kim Woo-jin", "Lee Woo-seok"]
    assert split_members("USANathan Chen, Adam Rippon") == ["Nathan Chen", "Adam Rippon"]
    assert split_members("Diana Bacosi / Gabriele Rossetti") == ["Diana Bacosi", "Gabriele Rossetti"]
    assert split_members("John McKernanJane MacDonald") == ["John McKernan", "Jane MacDonald"]


def test_team_event_detection():
    e = event_from_doc(ev_doc("Rowing at the 2024 Summer Olympics – Women's double sculls", {"gold": "Ann OneBea Two"}))
    assert e.is_team and [m.athlete for m in e.medals] == ["Ann One", "Bea Two"]
    s = event_from_doc(ev_doc("Rowing at the 2024 Summer Olympics – Women's single sculls", {"gold": "Ann One"}))
    assert not s.is_team


def test_title_is_authoritative_over_games_field():
    e = event_from_doc(ev_doc("Cycling at the 1988 Summer Olympics – Men's sprint", {"games": "1984 Summer"}))
    assert e.year == 1988


def test_tournament_infobox_maps_champion_fields():
    d = Doc("QT", "Ice hockey at the 2010 Winter Olympics – Men's tournament",
            "[Infobox international ice hockey competition]\n  winners: CAN\n  second: USA\n  third: FIN\n\nText.")
    e = event_from_doc(d)
    assert e.kind == "tournament" and e.is_team
    assert [(m.colour, m.athlete) for m in e.medals] == [("gold", "CAN"), ("silver", "USA"), ("bronze", "FIN")]


def test_results_table_with_dsq_row():
    prose = "Results table\nRank | Athlete | Nation | Mark\n1 | Ann One | FIN | 14.92 m\nDSQ | Bea Two | CZE | 15.19 m"
    e = event_from_doc(ev_doc("Athletics at the 2028 Summer Olympics – Women's triple jump", {"gold": "Ann One"}, prose))
    assert [(r.rank, r.athlete, r.flag) for r in e.results] == [("1", "Ann One", ""), ("DSQ", "Bea Two", "DSQ")]


def test_money_parsing():
    m = parse_money("$56–70 million[2]")
    assert (m.low, m.high, m.currency) == (56e6, 70e6, "USD")
    assert parse_money("₹10-12 crores").currency == "INR" and parse_money("₹10-12 crores").low == 1e8
    assert parse_money("50.9 crore").low == 50.9e7
    assert parse_money("") is None


def test_film_ratio_requires_same_currency():
    d = Doc("QF", "Some Film", "[Infobox film]\n  name: Some Film\n  director: Jo Doe\n  released: 1991\n"
                               "  budget: $40 million\n  gross: $152.4 million\n\nText.")
    f = film_from_doc(d)
    assert f.year == 1991 and f.directors == ["Jo Doe"] and round(f.gross_to_budget, 2) == 3.81


def test_office_terms_numbered_and_unnumbered():
    d = Doc("QO", "Pat Example", "[Infobox officeholder]\n  name: Pat Example\n  jr/sr: United States Senator\n"
            "  state: Maine\n  term_start: January 3, 2013\n  predecessor: A Prior\n  order1: 72nd Governor of Maine\n"
            "  term_start1: January 5, 1995\n  term_end1: January 8, 2003\n  predecessor1: B Before\n"
            "  successor1: C After\n\nText.")
    t = {x.index: x for x in terms_from_doc(d)}
    assert t[0].office == "United States Senator from Maine" and t[0].predecessor == "A Prior"
    assert t[1].office == "Governor of Maine" and t[1].predecessor == "B Before" and t[1].successor == "C After"
    assert t[1].days == 2925


def test_mentions_from_filmography_list():
    d = Doc("QP", "An Editor", "[Infobox person]\n  name: An Editor\n\nFilms directed by Jo Doe\n- First Film (1984)\n"
            "- Second Film (1985)\nFilms with other directors\n- Other Film (Al Other, 1986)")
    ms = mentions_from_doc(d)
    assert ("Films directed by Jo Doe", "Second Film", 1985) in {(m.section, m.item, m.year) for m in ms}
    assert any(m.item == "Other Film" and m.detail == "Al Other" for m in ms)


def test_source_header_and_authority():
    d = Doc("SYN-LA28-S999", "Some record", "[Synthetic document: notice.]\n\nSource: LA28 rowing jury (signed result)\n"
            "Published: 2028-07-23 22:15 PDT (UTC−07:00)\n\nBody text.", synthetic=True)
    s = source_from_doc(d)
    assert s.authority == 1 and s.published_iso == "2028-07-23T22:15:00-07:00" and s.body == "Body text."
    assert authority_of("Local sports bulletin")[0] == 5
    assert authority_of("LA28 competition director (binding safety bulletin)")[0] == 1
    assert authority_of("Third-party medal data feed (legacy format)")[0] == 4
    assert authority_of("Venue scoreboard operator")[0] == 3
    assert authority_of("Shooting federation (registration system)")[0] == 2


def test_corpus_counts(corpus_graph):
    g = corpus_graph
    assert len(g.sources) == 39
    assert len(g.events) >= 2740
    assert sum(1 for e in g.events if e.year == 2028) == 127
    assert not any(e.year == 2032 for e in g.events)
    assert sum(1 for e in g.events if any(m.slot == 2 and m.colour == "bronze" for m in e.medals)) > 300
