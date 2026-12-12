# EXO-SCAN System Architecture

## Monorepo Layout

- `frontend/`: Next.js (App Router), TypeScript, Tailwind CSS, and Plotly.js scientific UI.
- `backend/`: Python 3.11+ FastAPI service, SQLAlchemy ORM for PostgreSQL, CLI (`app.cli`), and NASA MAST / Exoplanet Archive TAP acquisition engine.
- `ml/`: PyTorch, Scikit-learn, and XGBoost transit classification pipelines (`preprocessing/`, `models/`, `experiments/`, `evaluation/`).
- `data/`: Local transient cache (`data/raw/`, `data/processed/`) ignored by Git plus `targets_seed.json`.
- `tests/`: Mocked unit tests (`tests/unit/`) and live NASA archive integration tests (`tests/integration/`).

## Separation of Concerns

1. **Acquisition Layer (`backend/app/acquisition/`)**: Deterministic, cache-backed NASA archive interface. Never fabricates telemetry; enforces strict product filtering (`_llc.fits` / `_lc.fits`), max file size limits, SHA-256 checksums, and full `.provenance.json` sidecars.
2. **Persistence Layer (`backend/app/db/`)**: PostgreSQL schema storing resolved targets (`astronomical_targets`) and observation provenance (`observation_records`).
3. **API & Presentation**: FastAPI exposes typed REST endpoints (`/api/v1/acquisition/*`), consumed by the Next.js + Plotly.js interactive light-curve explorer.
