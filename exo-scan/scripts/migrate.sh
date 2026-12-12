#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"

if [ -z "${DATABASE_URL:-}" ]; then
  echo "DATABASE_URL must be set before running database migrations." >&2
  exit 1
fi

cd "$BACKEND_DIR"
python3 -m alembic upgrade head
