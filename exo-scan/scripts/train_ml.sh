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

CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/ml/experiments/baseline_config.yaml}"
SEED="${SEED:-42}"
RUN_ID="${RUN_ID:-}"

ARGS=(--config "$CONFIG_PATH" --seed "$SEED")
if [ -n "$RUN_ID" ]; then
  ARGS+=(--run-id "$RUN_ID")
fi

echo "[EXO-SCAN ML] Running reproducible experiment with $PYTHON_BIN (config=$CONFIG_PATH, seed=$SEED)..."
"$PYTHON_BIN" -m ml.experiments.run_experiment "${ARGS[@]}" "$@"
