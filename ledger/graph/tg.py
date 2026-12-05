"""TigerGraph store: runs the installed queries (ledger/graph/queries.gsql) and returns the same rows as MemoryStore.

Every call appends one line to logs/tg_query_log.jsonl with a UTC timestamp, a request id, the query name, the exact
parameters sent, the row count, the latency and the outcome. The trace step for that call carries the same
request id, so submitted traces can be matched line by line against this log.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ledger.config import settings
from ledger.text import fold, name_key

LOG = Path(os.getenv("TG_QUERY_LOG", "")) if os.getenv("TG_QUERY_LOG") else settings.logs_dir / "tg_query_log.jsonl"


def connect(graph: str | None = None):
    from pyTigerGraph import TigerGraphConnection
    kw: dict[str, Any] = {"host": settings.tg_host, "graphname": graph if graph is not None else settings.tg_graph}
    if settings.tg_username:
        kw.update(username=settings.tg_username, password=settings.tg_password)
    if settings.tg_secret:
        kw.update(gsqlSecret=settings.tg_secret)
    conn = TigerGraphConnection(**kw)
    if settings.tg_secret and kw["graphname"]:
        conn.getToken(settings.tg_secret)
    return conn


def _attrs(v: dict) -> dict:
    a = dict(v.get("attributes", {}))
    a.setdefault("_id", v.get("v_id"))
    return {k.split(".")[-1] if "." in k and not k.startswith("@") else k: val for k, val in a.items()}


def _opt(x):
    return None if x is None or (isinstance(x, (int, float)) and x < 0) else x


def _event_row(v: dict) -> dict:
    a = _attrs(v)
    return {"doc": a["doc_id"], "title": a["title"], "sport": a["sport"], "event": a["event_name"], "year": a["year"],
            "season": a["season"], "games": a["games"], "series": a["series_key"], "venue": a["venue"],
            "date": a["date_text"], "competitors": _opt(a["competitors"]), "competitors_raw": a["competitors_raw"],
            "nations": _opt(a["nations"]), "is_team": a["is_team"], "kind": a["kind"], "prev_year": _opt(a["prev_year"]),
            "next_year": _opt(a["next_year"]), "synthetic": a["synthetic"], "medals": json.loads(a["medals_json"] or "[]")}


def _block(res: list[dict], key: str) -> Any:
    for b in res:
        if key in b:
            return b[key]
    return None


class RestppQueryRunner:
    """Runs installed queries as JSON POSTs to RESTPP with a bearer token.

    pyTigerGraph 2.0.4 builds the query string without escaping `%`, so LIKE patterns such as "%tolliver%" arrive
    garbled and match nothing; a JSON body carries every parameter (patterns, sets, vectors) exactly as written."""

    def __init__(self, conn):
        self.conn = conn
        self.http = httpx.Client(timeout=60.0)
        self.base = settings.tg_host.rstrip("/") + f"/restpp/query/{settings.tg_graph}/"
        self.token = getattr(conn, "apiToken", None) or self._mint()

    def _mint(self) -> str:
        tok = self.conn.getToken(settings.tg_secret) if settings.tg_secret else self.conn.getToken()
        if isinstance(tok, (tuple, list)):
            tok = tok[0]
        if isinstance(tok, dict):
            tok = tok.get("token", "")
        return str(tok)

    def runInstalledQuery(self, name: str, params: dict, timeout: int = 30000) -> list[dict]:
        for attempt in (1, 2):
            r = self.http.post(self.base + name, json=params, timeout=timeout / 1000 + 15,
                               headers={"Authorization": f"Bearer {self.token}", "GSQL-TIMEOUT": str(timeout)})
            if r.status_code in (401, 403) and attempt == 1:
                self.token = self._mint()      # token expired or rotated: mint once more and retry
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"RESTPP {name}: HTTP {r.status_code}: {r.text[:200]}")
            j = r.json()
            if j.get("error"):
                raise RuntimeError(f"RESTPP {name}: {j.get('message', '')[:200]}")
            return j.get("results", [])
        raise RuntimeError(f"RESTPP {name}: unauthorized")


class TigerGraphStore:
    is_tigergraph = True

    def __init__(self, conn, log_path: Path = LOG):
        self.conn = conn
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, max_wait_s: float = 0.0) -> "TigerGraphStore":
        t0 = time.monotonic()
        while True:
            try:
                return cls(RestppQueryRunner(connect()))
            except Exception:
                if max_wait_s <= 0 or time.monotonic() - t0 > max_wait_s:
                    raise
                time.sleep(10)

    # ------------------------------------------------------------------ plumbing
    def _call(self, query: str, params: dict, timeout_ms: int = 30000) -> tuple[list[dict], dict]:
        rid = uuid.uuid4().hex[:16]
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        t0 = time.monotonic()
        outcome, res = "ok", []
        try:
            res = self.conn.runInstalledQuery(query, params, timeout=timeout_ms)
        except Exception as e:  # logged, then re-raised: a failed graph call is never silent
            outcome = f"error: {type(e).__name__}: {str(e)[:200]}"
            raise
        finally:
            ms = int((time.monotonic() - t0) * 1000)
            line = {"ts_utc": ts, "request_id": rid, "graph": settings.tg_graph, "query": query,
                    "params": {k: (f"<vector dim={len(v)}>" if isinstance(v, list) and v and isinstance(v[0], float) else v)
                               for k, v in params.items()},
                    "ms": ms, "outcome": outcome}
            self._pending = line
        return res, {"request_id": rid, "ts_utc": ts, "params": line["params"], "_line": line}

    def _log(self, line: dict, rows: int) -> None:
        line["rows"] = rows
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def run(self, query: str, params: dict) -> tuple[list[dict], dict]:
        fn = getattr(self, "q_" + query)
        try:
            rows, meta = fn(**params)
        except Exception:
            line = getattr(self, "_pending", None)
            if line:
                self._log(line, 0)
            raise
        self._log(meta.pop("_line"), len(rows))
        return rows, meta

    def warm_up(self, max_wait_s: float = 240.0) -> None:
        """Savanna free-tier workspaces auto-suspend; the first requests after resume can fail while it warms up."""
        t0 = time.monotonic()
        while True:
            try:
                self.run("games_list", {})
                return
            except Exception:
                if time.monotonic() - t0 > max_wait_s:
                    raise
                time.sleep(10)

    # ------------------------------------------------------------------ queries (same rows as MemoryStore)
    def q_games_list(self):
        res, meta = self._call("games_list", {})
        rows = [{"games": a["games_id"], "year": a["year"], "season": a["season"], "events": a.get("@n", 0)}
                for a in map(_attrs, _block(res, "G") or [])]
        return sorted(rows, key=lambda r: (r["year"], r["season"])), meta

    def q_sport_list(self):
        res, meta = self._call("sport_list", {})
        rows = [{"sport": a["name"], "seasons": sorted(a.get("@seasons", [])), "events": a.get("@n", 0)}
                for a in map(_attrs, _block(res, "S") or [])]
        return sorted(rows, key=lambda r: r["sport"]), meta

    def q_series_catalog(self, sport: str = "", season: str = ""):
        res, meta = self._call("series_catalog", {"sport_fold": fold(sport), "season": season})
        rows = [{"series": a["series_key"], "sport": a["sport"], "event": a["event_name"], "season": a["season"],
                 "years": sorted(a.get("@years", []))} for a in map(_attrs, _block(res, "S") or [])]
        return sorted(rows, key=lambda r: r["series"]), meta

    def q_series_events(self, series: str):
        res, meta = self._call("series_events", {"series": series})
        return sorted((_event_row(v) for v in _block(res, "R") or []), key=lambda r: r["year"]), meta

    def q_games_events(self, games: str, sport: str = ""):
        res, meta = self._call("games_events", {"games": games, "sport_fold": fold(sport)})
        return [_event_row(v) for v in _block(res, "R") or []], meta

    def q_events_by_doc(self, docs: list[str]):
        res, meta = self._call("events_by_doc", {"docs": list(docs)})
        return [_event_row(v) for v in _block(res, "R") or []], meta

    def q_medal_tally(self, games: str, sport: str = "", colour: str = "gold", individual_only: bool = False):
        res, meta = self._call("medal_tally", {"games": games, "sport_fold": fold(sport), "colour": colour,
                                               "individual_only": bool(individual_only)})
        rows = [{"kind": "scan", "key": "", "noc": "", "medals": _block(res, "scanned") or 0, "events": [], "docs": []}]
        ath_noc = _block(res, "ath_noc") or {}
        for kind, block in (("noc", "noc_events"), ("athlete", "ath_events")):
            for k, items in (_block(res, block) or {}).items():
                pairs = sorted(x.split("|", 1) for x in items)
                rows.append({"kind": kind, "key": k, "noc": k if kind == "noc" else (sorted(ath_noc.get(k, [""])) or [""])[0],
                             "medals": len(pairs), "events": sorted(p[1] for p in pairs), "docs": sorted(p[0] for p in pairs)})
        return rows, meta

    def q_extreme_event(self, games: str, sport: str, measure: str, order: str):
        res, meta = self._call("extreme_event", {"games": games, "sport_fold": fold(sport), "measure": measure, "ord": order})
        ranked = _block(res, "ranked") or []
        rows = [{"kind": "scan", "doc": "", "event": "", "value": _block(res, "scanned") or 0,
                 "with_value": _block(res, "with_value") or 0}]
        if ranked:
            best = ranked[0]["val"]
            rows += [{"kind": "best", "doc": r["doc"], "event": r["ev_name"], "value": r["val"],
                      "with_value": rows[0]["with_value"]} for r in ranked if r["val"] == best]
        return rows, meta

    def q_repeat_winners(self, sport: str = "", season: str = "", colour: str = "gold", min_games: int = 2,
                         individual_only: bool = False):
        res, meta = self._call("repeat_winners", {"sport_fold": fold(sport), "season": season, "colour": colour,
                                                  "min_games": int(min_games), "individual_only": bool(individual_only)})
        years, docs = _block(res, "years") or {}, _block(res, "docs") or {}
        n = _block(res, "series_scanned") or 0
        rows = [{"kind": "scan", "athlete": "", "event": "", "sport": "", "season": "", "noc": "", "years": [], "docs": [],
                 "series_scanned": n}]
        for k, ys in years.items():
            if len(set(ys)) >= min_games:
                ath, _series, ev, sp, se, noc = k.split("||")
                rows.append({"kind": "winner", "athlete": ath, "event": ev, "sport": sp, "season": se, "noc": noc,
                             "years": sorted(set(ys)), "docs": sorted(docs.get(k, [])), "series_scanned": n})
        return rows, meta

    def q_find_athletes(self, key: str):
        res, meta = self._call("find_athletes", {"pattern": f"%{name_key(key)}%"})
        return [{"athlete": a["name"], "events": 0} for a in map(_attrs, _block(res, "R") or [])], meta

    def q_athlete_medals(self, athletes: list[str]):
        res, meta = self._call("athlete_medals", {"names": list(athletes)})
        rows = [{"athlete": r["athlete"], "doc": r["doc"], "sport": r["sport"], "event": r["ev_name"], "year": r["year"],
                 "season": r["season"], "colour": r["colour"], "noc": r["noc"], "team": r["team"]}
                for r in _block(res, "rows") or []]
        return rows, meta

    @staticmethod
    def _film(a: dict) -> dict:
        def money(p):
            if not a.get(p + "_raw"):
                return None
            return {"low": float(a[p + "_low"]), "high": float(a[p + "_high"]), "currency": a[p + "_ccy"],
                    "raw": a[p + "_raw"]}
        return {"doc": a["doc_id"], "title": a["title"], "year": _opt(a["year"]),
                "directors": [d for d in a["directors"].split("|") if d], "budget": money("budget"),
                "gross": money("gross"), "gross_to_budget": None if a["ratio"] is None or a["ratio"] < 0 else a["ratio"]}

    def q_films_by_director(self, key: str):
        res, meta = self._call("films_by_director", {"pattern": f"%{name_key(key)}%"})
        return [self._film(_attrs(v)) for v in _block(res, "R") or []], meta

    def q_films_by_title(self, key: str):
        res, meta = self._call("films_by_title", {"title_key": name_key(key)})
        return [self._film(_attrs(v)) for v in _block(res, "R") or []], meta

    def q_office_terms(self, person: str = "", office: str = ""):
        res, meta = self._call("office_terms", {"person_pattern": f"%{name_key(person)}%" if person else "%",
                                                "office_pattern": f"%{name_key(office)}%" if office else "%"})
        rows = []
        for a in map(_attrs, _block(res, "R") or []):
            rows.append({"term": a["term_id"], "person": a["person"], "doc": a["doc_id"], "office": a["office"],
                         "office_raw": a["office_raw"], "index": a["idx"], "start": a["term_start"], "end": a["term_end"],
                         "start_iso": a["start_iso"] or None, "end_iso": a["end_iso"] or None, "days": _opt(a["days"]),
                         "predecessor": a["predecessor"], "successor": a["successor"]})
        return sorted(rows, key=lambda r: r["term"]), meta

    def q_find_mentions(self, key: str):
        res, meta = self._call("find_mentions", {"item_key": name_key(key)})
        return [{"doc": r["doc"], "section": r["section"], "item": r["item"], "year": _opt(r["year"]),
                 "detail": r["detail"]} for r in _block(res, "rows") or []], meta

    def q_find_text(self, phrase: str, limit: int = 40):
        res, meta = self._call("find_text", {"pattern": f"%{fold(phrase)}%", "lim": int(limit)})
        return [{"chunk": a["chunk_id"], "doc": a["doc_id"], "title": a["title"], "section": a["section"],
                 "text": a["text"]} for a in map(_attrs, _block(res, "R") or [])], meta

    def q_claims_for(self, events: list[str], person: str = ""):
        res, meta = self._call("claims_for", {"events": list(events), "person_pattern": f"%{fold(person)}%" if person else ""})
        rows = []
        for a in map(_attrs, _block(res, "C") or []):
            rows.append({"claim": a["claim_id"], "doc": a["source_doc"], "events": [e for e in a["events_csv"].split(",") if e],
                         "subject": a["subject"], "attribute": a["attribute"], "value": a["val"] or None,
                         "population": a["population"] or None, "status": a["status"], "basis": a["basis"],
                         "authority": a["authority"], "source": a["source_descriptor"], "source_title": a["source_title"],
                         "published": a["published_iso"], "published_epoch": a["published_epoch"],
                         "valid_from_epoch": _opt(a["valid_from_epoch"]), "refers_to_epoch": _opt(a["refers_to_epoch"]),
                         "quote": a["quote"], "supersedes": [x for x in a["supersedes"].split(",") if x],
                         "derived_from": [x for x in a["derived_from"].split(",") if x]})
        return sorted(rows, key=lambda r: r["claim"]), meta

    def q_source_records(self):
        res, meta = self._call("source_records", {})
        rows = [{"doc": a["doc_id"], "title": a["title"], "source": a["descriptor"], "authority": a["authority"],
                 "published": a["published_iso"], "body": a["body"], "events": [e for e in a["events_csv"].split(",") if e]}
                for a in map(_attrs, _block(res, "S") or [])]
        return sorted(rows, key=lambda r: r["doc"]), meta

    def q_doc_chunks(self, docs: list[str]):
        res, meta = self._call("doc_chunks", {"docs": list(docs)})
        rows = [{"chunk": a["chunk_id"], "doc": a["doc_id"], "title": a["title"], "section": a["section"],
                 "ordinal": a["ordinal"], "text": a["text"]} for a in map(_attrs, _block(res, "R") or [])]
        return sorted(rows, key=lambda r: (r["doc"], r["ordinal"])), meta

    def q_chunk_search(self, vector: list[float], k: int = 8):
        res, meta = self._call("chunk_search", {"query_vector": [float(x) for x in vector], "k": int(k)})
        verts = _block(res, "v") or []
        dist_block = _block(res, "@@distances") or {}
        dist = {}
        if isinstance(dist_block, dict):
            dist = {str(k_): float(v_) for k_, v_ in dist_block.items()}
        rows = []
        for v in verts:
            a = _attrs(v)
            rows.append({"chunk": a["chunk_id"], "doc": a["doc_id"], "title": a["title"], "section": a["section"],
                         "text": a["text"], "score": -dist.get(a["chunk_id"], 0.0)})
        return sorted(rows, key=lambda r: -r["score"]), meta
