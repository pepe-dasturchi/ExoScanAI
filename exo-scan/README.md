# EXO-SCAN

**EXO-SCAN** is an end-to-end astronomical data acquisition, light-curve preprocessing, Box Least Squares (BLS) transit search, and machine learning candidate-ranking platform built around official **NASA Kepler** and **TESS** space-photometry archives.

> **Experimental Model Notice**: Models shipped in `ml/` (`logistic_regression`, `random_forest`, `xgboost`, `cnn_1d`) are **experimental Kepler KOI ranking classifiers**, not validated scientific planet detectors. Scores are uncalibrated (`is_calibrated_probability: false`) and cross-mission TESS generalization requires domain adaptation. Read [`../LIMITATIONS.md`](../LIMITATIONS.md) and [`../MODEL_EVALUATION.md`](../MODEL_EVALUATION.md) before use.

## Architecture

- **Frontend (`frontend/`)**: Next.js (App Router), TypeScript, Tailwind CSS, Plotly.js (configured for **Vercel** via `frontend/vercel.json`)
- **Backend (`backend/`)**: Python 3.11+, FastAPI, SQLAlchemy 2.0, **Alembic** migrations, Lightkurve, Astropy (configured for **Render** via `../render.yaml` or `backend/Dockerfile`)
- **Machine Learning (`ml/`)**: PyTorch, Scikit-learn, XGBoost (`preprocessing/`, `models/`, `experiments/`, `evaluation/`)
- **Database**: PostgreSQL (target catalog, observation provenance, and transit detection history)
- **Documentation (`docs/`, `research/`)**: Architecture, API reference, data formats, NASA licensing/attribution, preprocessing methodology, ML labeling policy, and deployment guide

## Quickstart Setup

1. **Copy environment templates** (never commit `.env` files):
   ```bash
   cp .env.example .env
   cp frontend/.env.example frontend/.env.local
   ```
   Set `POSTGRES_PASSWORD` and `DATABASE_URL` in `.env`.
2. **Install Python & Node dependencies**:
   ```bash
   bash scripts/setup.sh
   ```
3. **Run PostgreSQL migrations**:
   ```bash
   bash scripts/migrate.sh
   ```
4. **Start local stack**:
   ```bash
   bash scripts/dev.sh
   ```
   - Backend API docs: `http://localhost:8000/docs`
   - Frontend UI: `http://localhost:3000`

## Astronomical Data Acquisition CLI

Search, inspect, and selectively download Kepler/TESS FITS light curves without downloading bulk archives:

```bash
cd backend
PYTHONPATH=. python3 -m app.cli seeds
PYTHONPATH=. python3 -m app.cli search "Kepler-10"
PYTHONPATH=. python3 -m app.cli list "Kepler-10" --mission Kepler --cadence long
PYTHONPATH=. python3 -m app.cli download "Kepler-10" --max-files 1
```

Raw FITS files and `*.provenance.json` sidecars are stored in `data/raw/` and verified with SHA-256 checksums.

## Photometric Preprocessing, ML & Technical Demo

Run the 9-stage photometric preprocessing pipeline on a cached FITS file:

```bash
PYTHONPATH=backend python3 -m app.cli preprocess data/raw/<target>/<file>_llc.fits --period <days> --epoch <bkjd>
```

Reproduce the KOI tabular and 1D-CNN comparison experiment (split strictly by host star `kepid`):

```bash
PYTHONPATH=backend:. python3 -m ml.experiments.run_experiment --limit-per-class 300 --max-lc-stars-per-class 14 --seed 42
```

Run the self-contained technical demonstration and cold-vs-warm ML inference benchmark:

```bash
bash scripts/demo.sh
```

## Testing & Linting

```bash
bash scripts/test.sh
RUN_INTEGRATION_TESTS=1 bash scripts/test.sh
bash scripts/lint.sh
```

## Documentation & Scientific Audits

- [Deployment Guide (Vercel, Render, PostgreSQL)](docs/deployment.md)
- [System Architecture](docs/architecture.md)
- [FastAPI Backend API Reference](docs/api_reference.md)
- [Data Formats (`_llc.fits`, `LIGHTCURVE`, Provenance)](docs/data_formats.md)
- [Data Licensing & NASA Attribution](docs/data_licensing_and_attribution.md)
- [Reproducing NASA Downloads](docs/acquisition_reproducibility.md)
- [Photometric Preprocessing Methodology](docs/preprocessing_methodology.md)
- [ML Labeling Policy & Leakage Prevention](docs/ml_labeling_policy.md)
- [Research Audit Results](../RESEARCH_RESULTS.md)
- [Model Evaluation Report](../MODEL_EVALUATION.md)
- [Limitations & Unvalidated Model Boundaries](../LIMITATIONS.md)
- [Reproducibility Verification](../REPRODUCIBILITY.md)
