"""./build.sh corpus.jsonl -> parse, extract/link claims (cached), embed, create schema, load, install queries, count.

Usage: python scripts/build_graph.py CORPUS [--backend tigergraph|memory] [--skip-schema] [--skip-load] [--skip-install]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ledger.build import build  # noqa: E402
from ledger.config import settings  # noqa: E402
from ledger.graph.load import graph_counts, json_dump, load_all  # noqa: E402

GRAPH_DIR = ROOT / "ledger" / "graph"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--backend", default=settings.backend)
    ap.add_argument("--skip-schema", action="store_true")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--skip-install", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    llm = None
    try:
        from ledger.llm import ChatLLM
        llm = ChatLLM()
    except Exception as e:
        print(f"(no LLM configured: {e}; the committed claim cache must be complete)")
    g, claims, _ = build(a.corpus, llm=llm, with_vectors=True)
    import numpy as np
    from ledger.build import VECTORS
    vectors = np.load(VECTORS)
    if a.backend == "memory":
        from ledger.graph.memory import MemoryStore
        print("memory backend: build artifacts written to data/build/ (no TigerGraph)")
        return 0
    from ledger.graph.tg import connect
    if not a.skip_schema:
        admin = connect(graph="")
        existing = admin.gsql("ls")
        if f"Graph {settings.tg_graph}" in existing:
            print(f"graph {settings.tg_graph} already exists; schema step skipped (drop it in the UI to rebuild)")
        else:
            print("creating schema ...")
            print(admin.gsql((GRAPH_DIR / "schema.gsql").read_text(encoding="utf-8")))
    conn = connect()
    if not a.skip_load:
        t = time.time()
        print("loading ...")
        load_all(conn, g, claims, vectors)
        print(f"loaded in {time.time() - t:.0f}s")
    if not a.skip_install:
        t = time.time()
        print("installing queries (one INSTALL for all) ...")
        print(conn.gsql((GRAPH_DIR / "queries.gsql").read_text(encoding="utf-8")))
        print(f"installed in {time.time() - t:.0f}s")
    # TigerGraph 4.2 reports {"NeedRebuildServers": [...]}: an empty list means the HNSW index is up to date.
    for i in range(60):
        try:
            st = conn.getVectorIndexStatus()
        except Exception as e:
            print("vector index status unavailable:", type(e).__name__)
            break
        pending = st.get("NeedRebuildServers") if isinstance(st, dict) else None
        if pending == [] or "ready" in str(st).lower():
            print(f"vector index ready ({st})")
            break
        print("vector index rebuilding:", st)
        time.sleep(10)
    counts = graph_counts(conn)
    json_dump(ROOT / "results" / "graph_counts.json", counts)
    print("graph counts:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
