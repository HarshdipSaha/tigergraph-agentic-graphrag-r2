"""LLM client: OpenAI-compatible chat completions with strict JSON-schema output.

- temperature 0, fixed seed, low reasoning effort: the same question yields the same plan (verified on Groq).
- Key rotation across comma-separated keys on 429; the rotation state persists so a new run starts on a fresh key.
- Every call returns exact provider token counts; callers record them as trace steps, so answer totals are sums.
- A provider failure is raised, never papered over with a made-up answer.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import httpx

from ledger.config import ROOT, settings

_STATE = ROOT / ".llm_key_state.json"


@dataclass
class LLMResult:
    data: Any                 # parsed JSON object
    input_tokens: int
    output_tokens: int
    ms: int
    model: str


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 1500) -> LLMResult: ...


class ChatLLM:
    def __init__(self, keys: Optional[list[str]] = None, base_url: Optional[str] = None, model: Optional[str] = None,
                 effort: Optional[str] = None, seed: Optional[int] = None, timeout_s: float = 60.0):
        self.keys = keys if keys is not None else settings.llm_keys
        if not self.keys:
            raise LLMError("no LLM keys configured (GROQ_API_KEYS)")
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.effort = effort if effort is not None else settings.llm_reasoning_effort
        self.seed = settings.llm_seed if seed is None else seed
        self.client = httpx.Client(timeout=timeout_s)
        self.idx = self._load_idx()

    def _load_idx(self) -> int:
        try:
            return int(json.loads(Path(_STATE).read_text())["idx"]) % len(self.keys)
        except Exception:
            return 0

    def _save_idx(self) -> None:
        try:
            Path(_STATE).write_text(json.dumps({"idx": self.idx}))
        except OSError:
            pass

    def json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 1500) -> LLMResult:
        body: dict[str, Any] = {
            "model": self.model, "temperature": 0, "seed": self.seed, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        if self.effort:
            body["reasoning_effort"] = self.effort
        t0 = time.monotonic()
        attempts, rotations, last = 0, 0, ""
        while attempts < 6:
            attempts += 1
            key = self.keys[self.idx]
            try:
                r = self.client.post(f"{self.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {key}"})
            except httpx.HTTPError as e:
                last = f"transport: {type(e).__name__}"
                time.sleep(1.5 * attempts)
                continue
            if r.status_code == 200:
                j = r.json()
                u = j.get("usage", {})
                text = j["choices"][0]["message"].get("content") or "{}"
                return LLMResult(json.loads(text), int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                                 int((time.monotonic() - t0) * 1000), self.model)
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (401, 403, 429) and rotations < len(self.keys):
                rotations += 1
                self.idx = (self.idx + 1) % len(self.keys)
                self._save_idx()
                if r.status_code == 429 and rotations >= len(self.keys):
                    time.sleep(min(20.0, 2.0 * attempts))
                continue
            if r.status_code >= 500 or (r.status_code == 400 and "json" in r.text.lower()):
                time.sleep(0.8 * attempts)   # transient error or a rejected generation: retry the same request
                continue
            break
        raise LLMError(last)


class FakeLLM:
    """Scripted LLM for tests: returns the queued objects in order, token counts = word counts of the prompt."""

    def __init__(self, replies: list[Any]):
        self.replies = list(replies)
        self.calls: list[tuple[str, str, str]] = []

    def json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 1500) -> LLMResult:
        self.calls.append((name, system, user))
        if not self.replies:
            raise LLMError("FakeLLM script exhausted")
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(system, user)
        return LLMResult(reply, len((system + user).split()), len(json.dumps(reply).split()), 1, "fake")
