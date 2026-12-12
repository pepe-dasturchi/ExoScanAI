#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if command -v cygpath >/dev/null 2>&1; then
  ROOT_DIR="$(cygpath -m "$ROOT_DIR")"
fi

if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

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

echo "[EXO-SCAN] Starting FastAPI backend on :8000 and Next.js frontend on :3000"
(
  cd "$ROOT_DIR/backend"
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) PYTHON_PATH_SEPARATOR=';' ;;
    *) PYTHON_PATH_SEPARATOR=':' ;;
  esac
  PYTHONPATH="$ROOT_DIR/backend${PYTHON_PATH_SEPARATOR}$ROOT_DIR" "$PYTHON_BIN" -m uvicorn app.main:app --reload --host "${BACKEND_HOST:-0.0.0.0}" --port "${BACKEND_PORT:-8000}"
) &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

cd "$ROOT_DIR/frontend"
npm run dev
