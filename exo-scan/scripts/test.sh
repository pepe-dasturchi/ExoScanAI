#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if command -v cygpath >/dev/null 2>&1; then
  ROOT_DIR="$(cygpath -m "$ROOT_DIR")"
fi
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) PYTHON_PATH_SEPARATOR=';' ;;
  *) PYTHON_PATH_SEPARATOR=':' ;;
esac
export PYTHONPATH="$ROOT_DIR/backend${PYTHON_PATH_SEPARATOR}$ROOT_DIR"

if [ -n "${EXO_SCAN_PYTHON:-}" ]; then
  PYTHON_BIN="$EXO_SCAN_PYTHON"
elif [ -x "$ROOT_DIR/.venv/Scripts/python.exe" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/Scripts/python.exe"
elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif [ -x "/tmp/exoscan-venv/bin/python" ]; then
  PYTHON_BIN="/tmp/exoscan-venv/bin/python"
else
  PYTHON_BIN="python3"
fi

echo "[EXO-SCAN] Running mocked unit tests ($PYTHON_BIN)..."
"$PYTHON_BIN" -m unittest discover -s "$ROOT_DIR/tests/unit" -v

if [ "${RUN_INTEGRATION_TESTS:-0}" = "1" ]; then
  echo "[EXO-SCAN] Running live NASA archive integration tests..."
  "$PYTHON_BIN" -m unittest discover -s "$ROOT_DIR/tests/integration" -v
fi

if [ "${RUN_E2E_TESTS:-0}" = "1" ]; then
  echo "[EXO-SCAN] Running full-stack HTTP end-to-end tests..."
  node "$ROOT_DIR/tests/e2e/test_full_pipeline.mjs"
fi
