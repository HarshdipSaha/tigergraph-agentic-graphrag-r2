"""TigerGraphStore converts installed-query JSON into the same rows as MemoryStore and logs every call."""
import json

from ledger.graph.tg import RestppQueryRunner, TigerGraphStore


class FakeConn:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def runInstalledQuery(self, name, params, timeout=None):
        self.calls.append((name, params))
        return self.responses[name]


EVENT_V = {"v_id": "E1", "v_type": "Event", "attributes": {
    "doc_id": "E1", "title": "Rowing at the 2024 Summer Olympics – Women's eight", "sport": "Rowing", "sport_fold": "rowing",
    "event_name": "Women's eight", "year": 2024, "season": "Summer", "games": "2024 Summer",
    "series_key": "rowing|women's eight|Summer", "venue": "", "date_text": "", "competitors": -1, "competitors_raw": "",
    "nations": 8, "is_team": True, "kind": "event", "prev_year": 2020, "next_year": -1, "synthetic": False,
    "medals_json": json.dumps([{"colour": "gold", "slot": 1, "athlete": "Di One", "noc": "ROU", "team": True}])}}


def test_rows_and_log(tmp_path):
    conn = FakeConn({
        "series_events": [{"R": [EVENT_V]}],
        "medal_tally": [{"scanned": 3, "noc_events": {"ROU": ["E1|Women's eight"]},
                         "ath_events": {"Di One": ["E1|Women's eight"]}, "ath_noc": {"Di One": ["ROU"]}}],
        "extreme_event": [{"scanned": 3, "with_value": 2, "ranked": [{"doc": "E1", "ev_name": "Women's eight", "val": 8},
                                                                    {"doc": "E2", "ev_name": "Men's eight", "val": 8},
                                                                    {"doc": "E3", "ev_name": "Men's four", "val": 12}]}],
        "repeat_winners": [{"series_scanned": 4, "years": {"Ann||k||Men's single sculls||Rowing||Summer||NZL": [2016, 2020]},
                            "docs": {"Ann||k||Men's single sculls||Rowing||Summer||NZL": ["A1", "A2"]}, "min_games": 2}],
    })
    s = TigerGraphStore(conn, log_path=tmp_path / "log.jsonl")
    rows, meta = s.run("series_events", {"series": "rowing|women's eight|Summer"})
    assert rows[0]["competitors"] is None and rows[0]["nations"] == 8 and rows[0]["next_year"] is None
    assert rows[0]["medals"][0]["athlete"] == "Di One" and meta["request_id"]
    rows, _ = s.run("medal_tally", {"games": "2024 Summer", "sport": "Rowing", "colour": "gold", "individual_only": False})
    assert {r["kind"] for r in rows} == {"scan", "noc", "athlete"}
    assert next(r for r in rows if r["kind"] == "noc") == {"kind": "noc", "key": "ROU", "noc": "ROU", "medals": 1,
                                                          "events": ["Women's eight"], "docs": ["E1"]}
    assert conn.calls[-1][1]["sport_fold"] == "rowing"
    rows, _ = s.run("extreme_event", {"games": "2024 Summer", "sport": "Rowing", "measure": "nations", "order": "min"})
    assert [r["doc"] for r in rows if r["kind"] == "best"] == ["E1", "E2"] and conn.calls[-1][1]["ord"] == "min"
    rows, _ = s.run("repeat_winners", {"sport": "Rowing", "season": "", "colour": "gold", "min_games": 2, "individual_only": True})
    assert rows[1]["athlete"] == "Ann" and rows[1]["years"] == [2016, 2020] and rows[1]["noc"] == "NZL"
    log = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [l["query"] for l in log] == ["series_events", "medal_tally", "extreme_event", "repeat_winners"]
    assert all(l["outcome"] == "ok" and "ts_utc" in l and "request_id" in l and "rows" in l for l in log)


def test_failed_call_is_logged_and_raised(tmp_path):
    class Boom(FakeConn):
        def runInstalledQuery(self, name, params, timeout=None):
            raise RuntimeError("502 Bad Gateway")
    s = TigerGraphStore(Boom({}), log_path=tmp_path / "log.jsonl")
    try:
        s.run("games_list", {})
    except RuntimeError:
        pass
    line = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert line["outcome"].startswith("error") and line["rows"] == 0


def test_runner_reuses_token_already_acquired_by_connection():
    class AuthenticatedConnection:
        apiToken = "existing-test-token"

        def getToken(self, *args):
            raise AssertionError("The store tried to mint a second token during startup")

    runner = RestppQueryRunner(AuthenticatedConnection())
    try:
        assert runner.token == "existing-test-token"
    finally:
        runner.http.close()
