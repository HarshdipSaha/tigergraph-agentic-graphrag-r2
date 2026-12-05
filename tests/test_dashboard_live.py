import json

import pytest

from dashboard import live


def test_savanna_retries_first_query_after_loading_page(monkeypatch):
    attempts = []
    pauses = []
    monkeypatch.setattr(live.time, "sleep", pauses.append)

    def query():
        attempts.append("sport_list")
        if len(attempts) == 1:
            raise json.JSONDecodeError("Expecting value", "<!doctype html>", 0)
        return [{"sport": "Athletics"}]

    assert live.wait_for_savanna(query) == [{"sport": "Athletics"}]
    assert attempts == ["sport_list", "sport_list"]
    assert len(pauses) == 1


def test_savanna_does_not_retry_invalid_credentials(monkeypatch):
    def query():
        raise RuntimeError("RESTPP sport_list: HTTP 403")

    monkeypatch.setattr(live.time, "sleep", lambda _: pytest.fail("Retried invalid credentials"))
    with pytest.raises(RuntimeError, match="HTTP 403"):
        live.wait_for_savanna(query)
    assert "credentials" in live.savanna_message(RuntimeError("RESTPP sport_list: HTTP 403"))


def test_savanna_retries_an_http_500_from_the_catalog(monkeypatch):
    attempts = []
    monkeypatch.setattr(live.time, "sleep", lambda _: None)

    def query():
        attempts.append("games_list")
        if len(attempts) == 1:
            raise RuntimeError("RESTPP games_list: HTTP 500")
        return 23

    assert live.wait_for_savanna(query) == 23
    assert attempts == ["games_list", "games_list"]
