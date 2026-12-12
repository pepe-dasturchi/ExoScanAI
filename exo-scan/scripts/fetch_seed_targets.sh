#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_FILES="${1:-1}"

cd "$ROOT_DIR/backend"
for target in "Kepler-10" "Kepler-22" "Kepler-186" "Kepler-62" "KIC 11446443" "KIC 10666592"; do
  echo "[EXO-SCAN] Acquiring $target (max_files=$MAX_FILES)..."
  PYTHONPATH=. python3 -m app.cli download "$target" --mission Kepler --cadence long --max-files "$MAX_FILES"
done
