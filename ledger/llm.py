"""LLM client: OpenAI-compatible chat completions with strict JSON-schema output.

- temperature 0, fixed seed, low reasoning effort: the same question yields the same plan (verified on Groq).
- Key rotation across comma-separated keys on 429; the rotation state persists so a new run starts on a fresh key.
- Every call returns exact provider token counts; callers record them as trace steps, so answer totals are sums.
- A provider failure is raised, never papered over with a made-up answer.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import httpx

from ledger.config import ROOT, settings

_STATE = ROOT / ".llm_key_state.json"


def _duration_s(s: str) -> float:
    """Groq reset strings: '607ms', '7.66s', '1m2.5s', '46m4.8s'."""
    s = s.strip()
    if s.endswith("ms"):
        return float(s[:-2]) / 1000
    total, num = 0.0, ""
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            total += float(num or 0) * {"h": 3600, "m": 60, "s": 1}.get(ch, 0)
            num = ""
    return total + (float(num) if num else 0.0)


@dataclass
class LLMResult:
    data: Any                 # parsed JSON object
    input_tokens: int
    output_tokens: int
    ms: int
    model: str
    cost_usd: Optional[float] = None   # exact provider-reported cost when the provider returns one (xAI)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 1500) -> LLMResult: ...


class ChatLLM:
    def __init__(self, keys: Optional[list[str]] = None, base_url: Optional[str] = None, model: Optional[str] = None,
                 effort: Optional[str] = None, seed: Optional[int] = None, timeout_s: float = 60.0,
                 fallback: Optional["ChatLLM"] = None, max_wait_s: float = 300.0,
                 send_seed: Optional[bool] = None):
        self.keys = [_clean(k) for k in (keys if keys is not None else settings.llm_keys) if _clean(k)]
        if not self.keys:
            raise LLMError("no LLM keys configured (GROQ_API_KEYS)")
        self.fallback = fallback            # another provider, used when this one keeps failing (quota, outage)
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.effort = effort if effort is not None else settings.llm_reasoning_effort
        self.seed = settings.llm_seed if seed is None else seed
        self.send_seed = ("generativelanguage.googleapis.com" not in self.base_url) if send_seed is None else send_seed
        self.client = httpx.Client(timeout=timeout_s)
        self.idx = self._load_idx()
        self.cool: dict[int, float] = {}     # key index -> monotonic time when it may be used again
        self.dead: set[int] = set()          # keys rejected with 401/403
        self.budget: dict[int, tuple[int, float]] = {}   # key -> (remaining TPM tokens, monotonic reset time)
        self.max_wait_s = max_wait_s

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
        try:
            return self._json(system, user, schema, name, max_tokens)
        except LLMError:
            if self.fallback is None:
                raise
            return self.fallback.json(system, user, schema, name, max_tokens)

    def _json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 1500) -> LLMResult:
        body: dict[str, Any] = {
            "model": self.model, "temperature": 0, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        if self.send_seed:
            body["seed"] = self.seed
        if self.effort:
            body["reasoning_effort"] = self.effort
        t0 = time.monotonic()
        deadline = t0 + self.max_wait_s
        attempts, last, bad_json = 0, "", 0
        need = int(len(system + user) / 3.2) + max_tokens     # what the provider counts against tokens-per-minute
        while time.monotonic() < deadline and attempts < 40:
            attempts += 1
            now = time.monotonic()
            ready = [i for i in range(len(self.keys)) if self.cool.get(i, 0.0) <= now and i not in self.dead]
            if not ready:
                live = [self.cool.get(i, now) for i in range(len(self.keys)) if i not in self.dead]
                if not live:
                    break
                if self.fallback is not None and min(live) - now > 20:
                    last = last or "all keys rate-limited"
                    break           # quota exhausted for a while: hand the call to the fallback provider now
                time.sleep(max(0.2, min(min(live) - now, deadline - now)))
                continue
            # Prefer a key whose last-reported tokens-per-minute headroom covers this request (or has reset since).
            fits = [i for i in ready if self._headroom(i, now) >= need]
            if fits:
                self.idx = max(fits, key=lambda i: (self._headroom(i, now), -((i - self.idx - 1) % len(self.keys))))
            else:
                wake = min(self.budget.get(i, (0, now))[1] for i in ready)
                if wake > now and wake < deadline:
                    time.sleep(min(wake - now, 30.0))
                    continue
                self.idx = ready[0]
            key = self.keys[self.idx]
            try:
                r = self.client.post(f"{self.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {key}"})
            except httpx.HTTPError as e:
                last = f"transport: {type(e).__name__}"
                time.sleep(min(1.5 * attempts, 8))
                continue
            self._note_budget(self.idx, r)
            if r.status_code == 200:
                j = r.json()
                u = j.get("usage", {})
                text = j["choices"][0]["message"].get("content") or "{}"
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as e:
                    bad_json += 1
                    last = f"invalid JSON: {e}"
                    if bad_json > 4:
                        break
                    body["max_completion_tokens"] = int(max_tokens * (1 + 0.5 * bad_json))
                    continue
                self._save_idx()
                ticks = u.get("cost_in_usd_ticks")      # xAI: 1 USD = 1e10 ticks
                return LLMResult(parsed, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                                 int((time.monotonic() - t0) * 1000), self.model,
                                 round(ticks / 1e10, 8) if isinstance(ticks, (int, float)) else None)
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code == 429:
                self.cool[self.idx] = time.monotonic() + self._retry_after(r)
                self.idx = (self.idx + 1) % len(self.keys)
                continue
            if r.status_code in (401, 403):
                self.dead.add(self.idx)
                self.idx = (self.idx + 1) % len(self.keys)
                continue
            if r.status_code == 400 and "json" in r.text.lower():
                # a rejected generation repeats for an identical request: change the seed and allow more room
                bad_json += 1
                if bad_json > 4:
                    break
                if self.send_seed:
                    body["seed"] = self.seed + bad_json
                body["max_completion_tokens"] = int(max_tokens * (1 + 0.5 * bad_json))
                continue
            if r.status_code >= 500:
                time.sleep(min(0.8 * attempts, 5))   # transient error or a rejected generation: retry
                continue
            break
        raise LLMError(last)

    def _headroom(self, i: int, now: float) -> int:
        remaining, reset_at = self.budget.get(i, (10 ** 9, 0.0))
        return 10 ** 9 if reset_at <= now else remaining

    def _note_budget(self, i: int, r: httpx.Response) -> None:
        rem = r.headers.get("x-ratelimit-remaining-tokens")
        reset = r.headers.get("x-ratelimit-reset-tokens")
        if rem is None:
            return
        try:
            self.budget[i] = (int(float(rem)), time.monotonic() + _duration_s(reset or "0s"))
        except ValueError:
            pass

    @staticmethod
    def _retry_after(r: httpx.Response) -> float:
        h = r.headers.get("retry-after")
        try:
            if h:
                return max(0.5, float(h)) + 0.25
        except ValueError:
            pass
        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", r.text)
        if m:
            return (int(m.group(1) or 0) * 60 + float(m.group(2))) + 0.25
        return 5.0


def _clean(key: str) -> str:
    """Keys pasted from some editors carry a byte-order mark or other non-ASCII bytes; HTTP headers must be ASCII."""
    return "".join(c for c in (key or "") if 32 < ord(c) < 127)


PROVIDERS = {   # provider -> (base URL, key env names, default model, reasoning effort)
    "groq": ("https://api.groq.com/openai/v1", ("GROQ_API_KEYS", "GROQ_API_KEY"), "openai/gpt-oss-120b", "low"),
    "xai": ("https://api.x.ai/v1", ("XAI_API_KEY", "XAI_API_KEYS"), "grok-4.20-0309-non-reasoning", ""),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", ("GEMINI_API_KEYS", "GEMINI_API_KEY"),
               "gemini-3.5-flash", "low"),
}


def provider_llm(provider: str, model: str = "", fallback: Optional["ChatLLM"] = None) -> "ChatLLM":
    import os
    from ledger.config import _keys
    base, envs, default_model, effort = PROVIDERS[provider]
    base = os.getenv(f"{provider.upper()}_BASE_URL", "") or base
    keys = _keys(*envs)
    if provider == "groq":
        effort = os.getenv("LLM_REASONING_EFFORT", effort)
    elif provider == "gemini":
        effort = os.getenv("GEMINI_REASONING_EFFORT", effort)
    return ChatLLM(keys=keys, base_url=base, model=model or default_model, effort=effort, fallback=fallback,
                   max_wait_s=300.0 if fallback is None else 120.0)


def make_llm() -> "ChatLLM":
    """Primary provider from LLM_PROVIDER/LLM_MODEL, with LLM_FALLBACK_PROVIDER/LLM_FALLBACK_MODEL behind it."""
    import os
    primary = (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    fb_name = (os.getenv("LLM_FALLBACK_PROVIDER") or "").strip().lower()
    fallback = None
    if fb_name and fb_name != primary and fb_name in PROVIDERS:
        try:
            fallback = provider_llm(fb_name, os.getenv("LLM_FALLBACK_MODEL", "").strip() or _model_for(fb_name))
        except LLMError:
            fallback = None
    return provider_llm(primary, _model_for(primary), fallback=fallback)


def _model_for(provider: str) -> str:
    """GROQ_MODEL / XAI_MODEL pick a provider's model; LLM_MODEL is kept as the Groq model for older .env files."""
    import os
    m = os.getenv(f"{provider.upper()}_MODEL", "").strip()
    return m or (os.getenv("LLM_MODEL", "").strip() if provider == "groq" else "")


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
