#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[EXO-SCAN] Initializing local development environment in $ROOT_DIR"

if [ ! -f "$ROOT_DIR/.env" ]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  echo "[EXO-SCAN] Created .env from .env.example."
fi

if [ ! -x "$ROOT_DIR/.venv/bin/python" ] && python3 -m venv --help >/dev/null 2>&1; then
  python3 -m venv "$ROOT_DIR/.venv"
fi

if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$ROOT_DIR/backend/requirements.txt"
  "$PYTHON_BIN" -m pip install -r "$ROOT_DIR/ml/requirements.txt"
else
  echo "[EXO-SCAN] Python venv/pip unavailable; using system python3."
fi

mkdir -p "$ROOT_DIR/data/raw" "$ROOT_DIR/data/processed"

if [ ! -f "$ROOT_DIR/ml/experiments/runs/latest/evaluation_report.json" ] || [ ! -f "$ROOT_DIR/ml/models/artifacts/latest/tabular_transformer.json" ]; then
  echo "[EXO-SCAN] Training initial ML model artifacts and preprocessing transformer..."
  bash "$ROOT_DIR/scripts/train_ml.sh"
fi

if [ -d "$ROOT_DIR/frontend" ] && command -v npm >/dev/null 2>&1; then
  (cd "$ROOT_DIR/frontend" && npm install)
fi
echo "[EXO-SCAN] Setup complete."
