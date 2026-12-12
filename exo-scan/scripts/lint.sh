#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[EXO-SCAN] Running backend Python lint & formatting checks..."
if command -v ruff >/dev/null 2>&1; then
  ruff check "$ROOT_DIR/backend" "$ROOT_DIR/ml" "$ROOT_DIR/tests"
  ruff format --check "$ROOT_DIR/backend" "$ROOT_DIR/ml" "$ROOT_DIR/tests"
else
  python3 -m compileall -q "$ROOT_DIR/backend/app" "$ROOT_DIR/ml" "$ROOT_DIR/tests"
fi

echo "[EXO-SCAN] Running frontend TypeScript & ESLint checks..."
if [ -d "$ROOT_DIR/frontend/node_modules" ]; then
  (cd "$ROOT_DIR/frontend" && npm run lint && npx tsc --noEmit)
else
  echo "[EXO-SCAN] Skipping frontend npm lint (node_modules not installed in exo-scan/frontend)."
fi
