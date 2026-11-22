from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.jsonl"


@pytest.fixture(scope="session")
def corpus_graph():
    if not CORPUS.exists():
        pytest.skip("data/corpus.jsonl not present")
    from ledger.corpus import parse_corpus
    from ledger.parse.infobox import load_docs
    return parse_corpus(load_docs(CORPUS), with_chunks=False)
