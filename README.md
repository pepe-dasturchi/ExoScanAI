# ExoScan

ExoScan is a workbench for finding transiting exoplanets in public Kepler and
TESS data. It downloads real observations from NASA archives, reduces the
photometry, searches each light curve for periodic dips, and ranks the candidate
signals with machine-learning models trained on labelled stars. The output is a
prioritised shortlist with scores and diagnostics, not a claim that a planet has
been found.

## The problem, in plain terms

When a planet passes in front of its star, the star's brightness drops by a small,
regular amount. Detecting that pattern sounds straightforward and is not:

- The dips are small (often well under 1% of the star's brightness) and sit on top
  of gaps, stellar activity, and instrument systematics.
- Most periodic dips are not planets. Eclipsing binary stars, background eclipsing
  objects, and data artefacts produce a similar signal.
- The archives contain tens of thousands of candidates. Nobody can review all of
  them by eye, so the practical question is which ones deserve follow-up.

ExoScan automates the routine reduction and search, then uses models to put the
candidates in order. The ranking is there to save observer time, not to replace
the follow-up observations (radial velocity, additional sectors, high-resolution
imaging) that actually establish a planet.

## What the project contains

- **Data access.** TAP queries against the NASA Exoplanet Archive for KOI and TESS
  TOI labels plus stellar parameters, and MAST downloads of Kepler/TESS FITS light
  curves. Every downloaded product carries a SHA-256 provenance sidecar.
- **Reduction.** A nine-stage photometric pipeline: quality-bitmask filtering,
  normalisation, outlier rejection, gap-aware detrending, a CDPP estimate, a Box
  Least Squares search, phase folding, and an odd-versus-even depth comparison.
  Filter widths scale with cadence (29.4-minute Kepler long cadence versus
  2-minute TESS short cadence).
- **Models.**
  - Catalog track: 11 labelled observables (period, duration, depth, model SNR,
    impact factor, Rp/R*, density, Teff, logg, stellar radius, Kepler magnitude).
  - Photometric track: 9 features from the light curve/BLS plus basic host-star
    parameters. It deliberately leaves out the archive's own vetting flags
    (`koi_model_snr`, `koi_impact`, `koi_kepmag`) so the model is not just
    reading someone else's decision.
  - 1D CNN: three phase-folded views (global, local, odd-even) of 64 bins each,
    trained with PyTorch.
- **Evaluation.** Splits are grouped by host star so the same star never appears
  in two splits (65/15/20 train/validation/test, seed 42). Platt scaling is fit
  on validation, metrics include bootstrap intervals, and the reported scores are
  PR-AUC, ROC-AUC, Brier, and expected calibration error.
- **Interfaces.** A React/Vite workbench served by an Express and FastAPI backend,
  a Python CLI for search/download/preprocess, and a reproducible experiment
  runner.

## Results from this run

Configuration: 300 KOIs per class, 14 light-curve stars per class, 4 TESS stars
per class, seed 42. That is a deliberately small run; the repository default is
75 stars per class over the full catalog.

| Track | Model | Test PR-AUC | Test ROC-AUC |
| :--- | :--- | :---: | :---: |
| Catalog | Logistic Regression | 0.7377 | 0.8652 |
| Catalog | Random Forest | 0.9441 | 0.9724 |
| Catalog | XGBoost | 0.9586 | 0.9784 |
| BLS | Logistic Regression | 0.8464 | 0.9277 |
| BLS | Random Forest | 0.9288 | 0.9628 |
| BLS | XGBoost | 0.9314 | 0.9651 |
| 1D-CNN | Conv1D (26 examples) | 1.0000 | 1.0000 |
| TESS zero-shot | Logistic Regression | 0.6928 | 0.6996 |
| TESS zero-shot | Random Forest | 0.7125 | 0.7188 |
| TESS zero-shot | XGBoost | 0.7068 | 0.7382 |

Read the CNN row with suspicion: 26 training examples is far too few for a 1.0
score, and the result almost certainly reflects leakage or overfitting rather
than a genuinely perfect model. The TESS FITS evaluation cohort came back empty
in this run, so the cross-mission numbers are catalogue-only. These are single
seed results, not a final benchmark.

## What this is not

- It does not confirm planets. Confirmation needs false-positive elimination
  (eclipsing binaries, background blends, centroid shifts), additional sectors,
  and usually radial-velocity or TTV mass measurements.
- Model scores are ranking scores, not calibrated probabilities of planet
  existence. The API returns this disclaimer with every prediction.
- The models are trained on Kepler's labelled KOI cohort. Cross-mission use is
  exploratory and needs domain adaptation.
- Nothing here replaces peer review or follow-up observations.

## Run it locally

Prerequisites: Node 20+, Python 3.11+ (tested with 3.12), and network access to
NASA's archive endpoints.

```bash
npm install

# Python environment for the FastAPI service and training
uv venv --python 3.12 exo-scan/.venv
uv pip install --python exo-scan/.venv/Scripts/python.exe \
  -r exo-scan/backend/requirements.txt -r exo-scan/ml/requirements.txt

npm run dev        # http://localhost:3000
```

On Linux/macOS use `.venv/bin/python` in place of `Scripts/python.exe`. The dev
server proxies `/api` to the Python service; the first start takes a minute while
Vite compiles its dependency bundle.

Train the models (writes to `exo-scan/ml/models/artifacts/latest`):

```bash
bash exo-scan/scripts/train_ml.sh \
  --limit-per-class 300 \
  --max-lc-stars-per-class 14 \
  --tess-eval-stars-per-class 4
```

Set `EXO_SCAN_PYTHON` only if the auto-detected interpreter is wrong. Downloads
go to `exo-scan/data/raw`; the FITS files are cached between runs.

## Deploy it

The repository includes a Render blueprint (`render.yaml`) for the FastAPI service
and a PostgreSQL database. Practical notes for a free deployment:

- Render's free web service has 512 MB of RAM, sleeps after 15 minutes without
  traffic (about a minute to wake), and has no persistent disk. Keep trained
  artifacts in the image/repo rather than relying on local files.
- Render's free PostgreSQL expires after 30 days. For anything long-lived, point
  `DATABASE_URL` at a free Neon or Supabase Postgres instance instead.
- Build with CPU-only PyTorch; the default Linux wheel pulls CUDA libraries the
  service does not need.
- Serve the built frontend statically (`npm run build`, publish `dist`) and set
  `VITE_API_URL` to the API origin, then add that origin to `CORS_ORIGINS`.

## Repository layout

- `server.ts`, `src/` — Vite/React workbench and the API proxy (port 3000).
- `exo-scan/backend` — FastAPI service, acquisition clients, preprocessing,
  inference, Alembic migrations.
- `exo-scan/ml` — cohort construction, features, models, training runner,
  evaluation, and trained artifacts under `models/artifacts/latest`.
- `exo-scan/scripts` — setup, training, testing, and development helpers.

## Data and credit

This project uses data from the NASA Exoplanet Archive (IPAC/Caltech) and the
Mikulski Archive for Space Telescopes (STScI), from the Kepler, K2, and TESS
missions. It is an independent research project and is not affiliated with or
endorsed by NASA or STScI.