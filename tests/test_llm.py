import json
import httpx
from ledger.llm import ChatLLM, _duration_s, provider_llm


def test_groq_reset_strings():
    assert _duration_s("607ms") == 0.607
    assert _duration_s("7.66s") == 7.66
    assert _duration_s("1m2.5s") == 62.5
    assert abs(_duration_s("46m4.8s") - 2764.8) < 1e-9
    assert _duration_s("0s") == 0.0


def test_gemini_omits_seed_and_retries_truncated_json(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    seen_bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "length", "message": {"content": "{\"ok\": "}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": "{\"ok\": true}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8},
        })

    llm = provider_llm("gemini")
    llm.client = httpx.Client(transport=httpx.MockTransport(handler))
    res = llm.json("sys", "usr", {"type": "object"}, "t", max_tokens=100)
    assert res.data == {"ok": True}
    assert res.model == "gemini-3.5-flash"
    assert len(seen_bodies) == 2
    assert "seed" not in seen_bodies[0]
    assert seen_bodies[1]["max_completion_tokens"] > seen_bodies[0]["max_completion_tokens"]


def test_groq_keeps_seed(monkeypatch):
    seen_bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": "{\"ok\": 1}"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })

    llm = ChatLLM(keys=["gsk-test"], base_url="https://api.groq.com/openai/v1", model="openai/gpt-oss-120b")
    llm.client = httpx.Client(transport=httpx.MockTransport(handler))
    res = llm.json("sys", "usr", {"type": "object"}, "t")
    assert res.data == {"ok": 1}
    assert seen_bodies[0]["seed"] == llm.seed
