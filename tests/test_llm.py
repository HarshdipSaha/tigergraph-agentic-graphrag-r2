from ledger.llm import _duration_s


def test_groq_reset_strings():
    assert _duration_s("607ms") == 0.607
    assert _duration_s("7.66s") == 7.66
    assert _duration_s("1m2.5s") == 62.5
    assert abs(_duration_s("46m4.8s") - 2764.8) < 1e-9
    assert _duration_s("0s") == 0.0
