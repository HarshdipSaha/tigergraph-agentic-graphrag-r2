"""The query API both stores implement. Each method is one installed GSQL query (agent tools never write GSQL).

`Traced` wraps a store and records every call as a trace step (and, for TigerGraph, a query-log line with the same
timestamp and request id). Tools only ever see a `Traced` store, so no graph access can escape the trace.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Protocol

QUERIES = [
    "games_list", "sport_list", "series_catalog", "series_events", "games_events", "events_by_doc", "medal_tally",
    "extreme_event", "repeat_winners", "find_athletes", "athlete_medals", "films_by_director", "films_by_title",
    "office_terms", "find_mentions", "find_text", "claims_for", "source_records", "doc_chunks", "chunk_search",
]


class Store(Protocol):
    is_tigergraph: bool

    def run(self, query: str, params: dict) -> tuple[list[dict], dict]:
        """Run an installed query; return (rows, meta). meta may carry request_id."""


class Traced:
    def __init__(self, store: Store, on_step: Callable[[dict], None]):
        self.store, self.on_step = store, on_step

    def __getattr__(self, query: str) -> Callable[..., list[dict]]:
        if query not in QUERIES:
            raise AttributeError(query)

        def call(**params: Any) -> list[dict]:
            t0 = time.monotonic()
            rows, meta = self.store.run(query, params)
            ms = int((time.monotonic() - t0) * 1000)
            step = {"tool": query, "tigergraph": self.store.is_tigergraph, "query": query,
                    "params": _loggable(meta.get("params", params)), "rows": len(rows), "ms": ms}
            if meta.get("request_id"):
                step["request_id"] = meta["request_id"]      # same id and timestamp as the query-log line
                step["ts_utc"] = meta.get("ts_utc")
            self.on_step(step)
            return rows
        return call


def _loggable(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, list) and v and isinstance(v[0], float):
            out[k] = f"<vector dim={len(v)}>"
        else:
            out[k] = v
    return out


def first(rows: list[dict]) -> Optional[dict]:
    return rows[0] if rows else None
