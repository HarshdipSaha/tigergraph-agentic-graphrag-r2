#!/usr/bin/env bash
# One-command build: ./build.sh corpus.jsonl
# Parses the corpus, extracts and links source-record claims (cached), embeds chunks, creates the TigerGraph schema,
# loads all vertices/edges, installs the queries and writes results/graph_counts.json.
set -euo pipefail
cd "$(dirname "$0")"
CORPUS="${1:?usage: ./build.sh corpus.jsonl}"
PY="${PYTHON:-python}"
"$PY" -m pip install -q -r requirements.txt
"$PY" scripts/build_graph.py "$CORPUS"
