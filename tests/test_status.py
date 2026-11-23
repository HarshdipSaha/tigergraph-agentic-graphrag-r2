from ledger.agent.compose import derive_status


def test_everything_missing_is_not_in_corpus():
    assert derive_status({"answer": "R1 and R2 only", "asked_values": ["names of the two athletes"],
                          "missing_values": ["names of the two athletes"]}) == "not_in_corpus"


def test_some_missing_is_partial():
    assert derive_status({"answer": "11 and 14 minute reports", "asked_values": ["what accounts say", "what is confirmed"],
                          "missing_values": ["confirmed duration"]}) == "partial"


def test_nothing_missing_is_answered():
    assert derive_status({"answer": "No.", "asked_values": ["does absence prove no pause"], "missing_values": []}) == "answered"


def test_null_answer_is_not_in_corpus():
    assert derive_status({"answer": None, "asked_values": ["x"], "missing_values": []}) == "not_in_corpus"
