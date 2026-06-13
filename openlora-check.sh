#!/usr/bin/env bash
# OpenLoRA end-to-end smoke test (network-free).
#
# Exercises the lifecycle stages that do not need a GPU or a running server:
#   1. data-gen   : scrape the sample corpus -> JSONL + manifest (status: data-ready)
#   2. train      : --dry-run validates the JSONL shape without torch
#   3. validate   : manifest schema + composition checks pass
#   4. manager    : list reads the manifest (no server contact)
#   5. pytest     : pure-function unit tests
#
# Usage:  ./openlora-check.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

export OPENLORA_TRAINING_DATA="$WORK/training-data"
export OPENLORA_LORA_DIR="$WORK/lora"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${PYTHON:-python3}"

echo "== [1/5] data-gen: scrape examples/sample_docs -> JSONL =="
"$PY" -m openlora.data_gen --adapter code-docstrings --source "$ROOT/examples/sample_docs"

echo "== [2/5] train --dry-run: validate JSONL shape (no torch) =="
"$PY" -m openlora.train --adapter code-docstrings --dry-run

echo "== [3/5] validate: manifest schema + composition =="
"$PY" -m openlora.validator check

echo "== [4/5] manager list: read manifest (no server) =="
"$PY" -m openlora.manager list

echo "== [5/5] pytest: pure-function unit tests =="
if "$PY" -c "import pytest" 2>/dev/null; then
  "$PY" -m pytest -q
else
  echo "   (pytest not installed — skipping unit tests; pip install pytest to run them)"
fi

echo
echo "OK — OpenLoRA smoke test passed."
