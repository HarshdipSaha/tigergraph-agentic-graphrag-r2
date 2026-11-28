"""Settings from the environment (.env). Every key is listed in .env.example."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Allow Streamlit Cloud st.secrets to populate missing env vars before Settings() is instantiated.
try:
    import streamlit as _st
    for _k, _v in _st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass


def _keys(*names: str) -> list[str]:
    for n in names:
        v = os.getenv(n, "")
        if v.strip():
            return [k.strip() for k in v.split(",") if k.strip()]
    return []


@dataclass(frozen=True)
class Settings:
    tg_host: str = os.getenv("TG_HOST", "")
    tg_graph: str = os.getenv("TG_GRAPH", "LedgerR2")
    tg_secret: str = os.getenv("TG_SECRET", "")
    tg_username: str = os.getenv("TG_USERNAME", "")
    tg_password: str = os.getenv("TG_PASSWORD", "")
    llm_keys: list[str] = field(default_factory=lambda: _keys("GROQ_API_KEYS", "GROQ_API_KEY"))
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    llm_reasoning_effort: str = os.getenv("LLM_REASONING_EFFORT", "low")
    llm_seed: int = int(os.getenv("LLM_SEED", "7"))
    fallback_key: str = os.getenv("FALLBACK_API_KEY", "")
    fallback_base_url: str = os.getenv("FALLBACK_BASE_URL", "")
    fallback_model: str = os.getenv("FALLBACK_MODEL", "")
    embed_model: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    backend: str = os.getenv("LEDGER_BACKEND", "tigergraph")
    build_dir: Path = ROOT / "data" / "build"
    cache_dir: Path = ROOT / "data" / "cache"
    logs_dir: Path = ROOT / "logs"


settings = Settings()
