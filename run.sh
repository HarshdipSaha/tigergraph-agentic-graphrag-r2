#!/usr/bin/env bash
# One-command run: ./run.sh questions.jsonl answers.jsonl
# Answers every question with TigerGraph at answer time; writes one JSON line per question with the full trace,
# and appends every TigerGraph call to logs/tg_query_log.jsonl.
set -euo pipefail
cd "$(dirname "$0")"
IN="${1:?usage: ./run.sh questions.jsonl answers.jsonl}"
OUT="${2:?usage: ./run.sh questions.jsonl answers.jsonl}"
PY="${PYTHON:-python}"
"$PY" scripts/run.py "$IN" "$OUT" --backend "${LEDGER_BACKEND:-tigergraph}"
