"""Build step shared by ./build.sh and tests: parse the corpus, extract/link claims, chunk, embed.

Artifacts in data/build/: graph.pkl (parsed records + claims), chunk_vectors.npy (normalised embeddings).
The claim cache data/cache/claims_raw.jsonl is committed so a rebuild spends no LLM tokens.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ledger.claims import build_claims, extract_all, link_records
from ledger.config import settings
from ledger.corpus import GraphData, parse_corpus
from ledger.parse.infobox import load_docs

GRAPH_PKL = settings.build_dir / "graph.pkl"
VECTORS = settings.build_dir / "chunk_vectors.npy"
CLAIM_CACHE = settings.cache_dir / "claims_raw.jsonl"


def build(corpus: str | Path, llm=None, with_vectors: bool = True, log=print) -> tuple[GraphData, list, dict]:
    t0 = time.time()
    docs = load_docs(corpus)
    g = parse_corpus(docs)
    log(f"parsed {len(docs)} docs: {len(g.events)} events, {len(g.films)} films, {len(g.terms)} office terms, "
        f"{len(g.mentions)} mentions, {len(g.sources)} source records, {len(g.chunks)} chunks ({time.time() - t0:.1f}s)")
    raw, stats = extract_all(llm, g.sources, CLAIM_CACHE, log=log)
    links = link_records(g.sources, raw, g.events)
    claims = build_claims(g.sources, raw, links)
    log(f"claims: {len(claims)} from {len(g.sources)} records (cache hits {stats['cached']}, extracted {stats['extracted']}, "
        f"build-time tokens {stats['input_tokens']} in / {stats['output_tokens']} out)")
    settings.build_dir.mkdir(parents=True, exist_ok=True)
    with open(GRAPH_PKL, "wb") as f:
        pickle.dump((g, claims), f)
    if with_vectors:
        texts = [c.section + ". " + c.text for c in g.chunks]
        digest = hashlib.sha256(("\n".join(texts) + "|" + settings.embed_model).encode("utf-8")).hexdigest()
        meta_path = VECTORS.with_suffix(".meta.json")
        cached = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if VECTORS.exists() and cached.get("sha256") == digest:
            log(f"chunk vectors reused ({len(texts)} chunks, sha256 {digest[:12]})")
        else:
            from ledger.embed import embed
            t1 = time.time()
            np.save(VECTORS, embed(texts, batch_size=128))
            meta_path.write_text(json.dumps({"sha256": digest, "chunks": len(texts), "model": settings.embed_model}))
            log(f"embedded {len(texts)} chunks ({time.time() - t1:.0f}s)")
    return g, claims, stats


def load_built() -> tuple[GraphData, list, Optional[np.ndarray]]:
    with open(GRAPH_PKL, "rb") as f:
        g, claims = pickle.load(f)
    vecs = np.load(VECTORS) if VECTORS.exists() else None
    return g, claims, vecs
