# EXO-SCAN — Post-Development Technical & Scientific Audit

**Audit Mode:** Independent Read-Only Inspection & Verification (no repository source files were modified)  
**Environment Observed:** Linux container (`Node v22.23.5`, `Python 3.11.2`)  
**Python Scientific/Backend Stack Present:** **None** (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `sqlalchemy`, `alembic`, `psycopg`, `numpy`, `scipy`, `astropy`, `lightkurve`, `scikit-learn`, `xgboost`, `torch`, `pyyaml` all failed `importlib.util.find_spec` with missing status). All observed Python executions ran under pure-Python standard-library fallbacks.

---

## Executive Summary

EXO-SCAN has a well-structured domain architecture for NASA Exoplanet Archive / MAST FITS acquisition, deterministic 9-stage light-curve preprocessing, and star-grouped ML evaluation scaffolding. **However, the system is currently non-functional end-to-end, has zero trained ML model artifacts on disk, contains critical serialization bugs that corrupt real library (`scikit-learn`, `xgboost`, `torch`) checkpoints, overrides blind BLS transit search with an unrelated companion planet period on confirmed multi-planet stars, relies on fake UI fallbacks for missing models, and ships two diverging web stacks with broken deployment configurations.**

### Summary of Executed Verification Checks

| Check / Command | Actual Outcome | Key Observation |
| :--- | :--- | :--- |
| `bash exo-scan/scripts/test.sh` | **PASS** (`24 tests in 19.346s OK`) | Uses mocked NASA HTTP payloads, temp directories, and in-memory `fastapi`/`pydantic` stubs in `test_fastapi_backend.py`. |
| `PYTHONPATH=exo-scan/backend:exo-scan RUN_INTEGRATION_TESTS=1 python3 -m unittest discover -s exo-scan/tests/integration -v` | **FAIL** (`2 tests, failures=1`, exit `1`) | `Kepler-10` MAST FITS download + cache hit passed (`59.5s`), but full detection/ML test failed at `test_nasa_live.py:121` (`'unavailable' != 'completed'`). |
| `node exo-scan/tests/e2e/test_full_pipeline.mjs` | **FAIL** (exit `1`) | `server.ts` booted and served `/health` (`200`), then aborted at `test_full_pipeline.mjs:71`: `ML artifacts must be trained and ready (false !== true)`. |
| `bash exo-scan/scripts/demo.sh` | **FAIL** (exit `1`) | Acquisition/preprocessing succeeded, then crashed at `demo.py:106` -> `ml_inference_service.py:269` (`MODEL_ARTIFACT_NOT_FOUND` for `random_forest`, `run_id='latest'`). |
| `PYTHONPATH=exo-scan/backend:exo-scan EXO_SCAN_DATA_DIR=exo-scan/data python3 -m app.backend_bridge health` | **DEGRADED 200 OK** | `database_connected: false`, `ml_artifacts_ready: false`, `available_models: []`. |
| Live `Kepler-10` probe (`PhotometricPreprocessor` + `detection_service`) | **PARTIAL FAIL** | Blind BLS recovered Kepler-10b (`P=0.83679 d`, `depth=139.69 ppm`, `snr=20.83`, `detected=True`), bit-identical across 2 runs. Catalog-seeded `planets[0]` selected `P=151.06 d` on a `9.7 d` Q0 FITS, yielding `depth=-4.21 ppm`, `snr=-0.26`, `signal_detected=False`. |
| `npm run lint` (root Vite/TS) | **PASS** | `tsc --noEmit` exited `0`. |
| `npm run build` (root Vite/TS) | **PASS** (`3.51s`) | Built SPA bundle (`dist/assets/plotly.min-BU_gkGmi.js` emitted at `4,636.88 kB` warning). |
| `bash exo-scan/scripts/lint.sh` | **PARTIAL / SKIPPED** (exit `0`) | `ruff` missing (fell back to `python3 -m compileall`); Next.js lint skipped because `exo-scan/frontend/node_modules` is absent. |
| `exo-scan/frontend` build / test | **NOT EXECUTED** | `exo-scan/frontend/node_modules/` does not exist; Next.js frontend was never compiled or tested in this environment. |

---

## Audit Findings by Category

---

## A. Fully implemented and verified

### A.1 Live NASA Exoplanet Archive TAP & MAST CAOM FITS Acquisition with SHA-256 Caching
- **Exact File Path:** `/exo-scan/backend/app/acquisition/nasa_clients.py` (lines 34–583), `/exo-scan/backend/app/acquisition/service.py` (lines 62–293), `/exo-scan/backend/app/acquisition/fits_parser.py` (lines 172–348), `/exo-scan/backend/app/acquisition/cache.py`
- **Problem Description (Verified Scope):** Host-allowlisted HTTPS requests (`mast.stsci.edu`, `archive.stsci.edu`, `exoplanetarchive.ipac.caltech.edu`), retry/timeout deadlines (`HttpTransport`), real FITS header/BINTABLE IEEE-754 parsing via pure Python (`_parse_pure_python`), atomic `.fits.tmp` writes, SHA-256 checksums, and provenance sidecar registration.
- **Evidence:**
  - `test_acquisition_mocked.py` passed under `bash exo-scan/scripts/test.sh`.
  - Live integration test `test_real_kepler10_search_download_and_cache` in `/exo-scan/tests/integration/test_nasa_live.py` passed against live NASA TAP and MAST servers, downloading a real `Kepler-10` `_llc.fits` file (`kplr011904151-2009131105131_llc.fits`, `valid_cadences=472`) and verifying `cache_hit=True` on second fetch.
- **Recommended Fix:** None required for core Kepler long-cadence retrieval; note FITS array columns (`TFORM` repeat > 1 on multidimensional tables) are not supported in `_parse_pure_python` unless scalar BINTABLE columns are used.
- **Priority:** Info (Verified)

### A.2 Deterministic 9-Stage Photometric Preprocessing & Pure-Python Blind BLS Transit Search
- **Exact File Path:** `/exo-scan/backend/app/preprocessing/operations.py` (lines 65–896), `/exo-scan/backend/app/preprocessing/pipeline.py`
- **Problem Description (Verified Scope):** Bitmask quality filtering, median/mean/ppm flux normalization, asymmetric MAD sigma-clipping with coherent-dip protection, gap-aware iterative Savitzky-Golay / running-median continuum detrending, CDPP 6.5-hr estimation, phase folding, odd/even transit comparison, and blind BLS grid search (`_bls_period_search_with_spectrum`) with config-hash determinism.
- **Evidence:**
  - `test_preprocessing_pipeline.py` passed under `bash exo-scan/scripts/test.sh`.
  - Live probe on downloaded `Kepler-10` Q0 FITS (`kplr011904151-2009131105131_llc.fits`) with `period_days=None, run_bls_search=True` produced `method="Box Least Squares (BLS) Search"`, `period_days=0.83679`, `duration_hours=2.5`, `depth_ppm=139.69`, `snr=20.83`, `signal_detected=True`, and bit-for-bit identical `processed_flux` across two consecutive runs (`config_hash="2195ed11e38bdb9b"`).
- **Recommended Fix:** None for core deterministic Kepler long-cadence execution (see Category `C` and `E` for TESS cadence mismatches and `detection_service.py` period override).
- **Priority:** Info (Verified)

### A.3 Root React/Vite Frontend TypeScript Check & Production Bundle Build
- **Exact File Path:** `/package.json`, `/tsconfig.json`, `/vite.config.ts`, `/src/App.tsx`, `/src/components/**`
- **Problem Description (Verified Scope):** TypeScript compilation (`tsc --noEmit`) and Vite production bundling (`vite build`) compile cleanly without syntax or type errors.
- **Evidence:**
  - `npm run lint` (`tsc --noEmit`) exited `0`.
  - `npm run build` (`vite build`) completed in `3.51s` (producing `dist/assets/plotly.min-BU_gkGmi.js`, `4,636.88 kB`).
- **Recommended Fix:** Consider dynamic/route-based code splitting for `plotly.js-dist-min` to reduce initial bundle weight below `500 kB`.
- **Priority:** Info (Verified)

### A.4 Host-Star Grouped Splitting & Catalog Leakage Exclusion Policy
- **Exact File Path:** `/exo-scan/ml/data/labeling.py`, `/exo-scan/ml/data/splitting.py`
- **Problem Description (Verified Scope):** Excludes `CANDIDATE` rows from supervised labels (`CONFIRMED -> 1`, `FALSE POSITIVE -> 0`), omits Kepler vetting flags/disposition scores (`koi_fpflag_*`, `koi_score`, `koi_pdisposition`) from `TABULAR_PHYSICAL_FEATURES`, and groups Train/Val/Test splits strictly by host `kepid` with zero star overlap.
- **Evidence:** Verified directly in `ml/data/labeling.py`, `ml/data/splitting.py`, and verified in `test_ml_framework.py` (`test_labeling_policy_and_leakage_exclusion`, `test_star_grouped_split_prevents_leakage`).
- **Recommended Fix:** None for grouping logic (see Category `C` for TAP query ordering bias and extracted vs. catalog feature drift).
- **Priority:** Info (Verified)

---

## B. Implemented but not tested

### B.1 Real FastAPI HTTP App, Pydantic Request Validation, Middleware & OpenAPI Routing
- **Exact File Path:** `/exo-scan/backend/app/main.py` (lines 45–113), `/exo-scan/backend/app/api/routes/*.py`, `/exo-scan/tests/unit/test_fastapi_backend.py` (lines 27–161)
- **Problem Description:** The unit test suite monkeypatches `sys.modules["fastapi"]` and `sys.modules["pydantic"]` with minimal custom stub classes (`_MiniRouter`, `_MiniFastAPI`, `_MiniBaseModel`) whenever `fastapi`/`pydantic` are absent (as in this environment). Therefore, FastAPI routing, `TestClient`, Pydantic field validators (`Literal`, regexes, bounds), CORS middleware, security headers middleware (`X-Frame-Options: DENY`), lifespan `warmup_models()`, and FastAPI exception handlers have never been executed or tested against the real frameworks.
- **Evidence:** `exo-scan/tests/unit/test_fastapi_backend.py:27-161` installs fake `fastapi` and `pydantic` modules before importing `app.*`; `fastapi`, `uvicorn`, and `pydantic` are all `MISSING` in `python3` in this environment.
- **Recommended Fix:** Install `/exo-scan/backend/requirements.txt` in CI and the runtime environment, remove mock framework shims from fast unit CI gates (or fail cleanly when core web dependencies are missing), and run real `fastapi.testclient.TestClient` integration tests over `app.main:app`.
- **Priority:** High

### B.2 Third-Party Numerical & ML Library Code Paths (`numpy`, `scipy`, `astropy`, `lightkurve`, `scikit-learn`, `xgboost`, `torch`)
- **Exact File Path:** `/exo-scan/backend/app/acquisition/fits_parser.py` (lines 139–169), `/exo-scan/backend/app/preprocessing/operations.py` (lines 137–142, 655–681), `/exo-scan/ml/models/random_forest.py` (lines 86–104, 204–228), `/exo-scan/ml/models/xgboost_model.py` (lines 102–122, 213–217), `/exo-scan/ml/models/cnn_1d.py` (lines 75–120, 286–292), `/exo-scan/ml/models/logistic_regression.py`
- **Problem Description:** None of the third-party numerical or ML packages (`numpy`, `scipy`, `astropy`, `lightkurve`, `scikit-learn`, `xgboost`, `torch`) are installed in the runtime environment. All tests that passed ran exclusively on pure-Python fallback branches, masking fatal serialization bugs in the `scikit-learn`, `xgboost`, and `torch` branches (see Category `E.3`).
- **Evidence:** Container probe confirmed all 15 scientific/ML Python packages raise `ModuleNotFoundError`; `detect_scientific_engine()` returns `"python-stdlib"`.
- **Recommended Fix:** Install both `exo-scan/backend/requirements.txt` and `exo-scan/ml/requirements.txt` and add dual-backend parity unit tests (`fit -> save -> load -> predict_scores` in isolated clean instances).
- **Priority:** Critical

### B.3 Secondary Next.js Frontend (`/exo-scan/frontend`) Build, Lint, and Runtime Verification
- **Exact File Path:** `/exo-scan/frontend/package.json`, `/exo-scan/frontend/src/app/**`, `/exo-scan/scripts/lint.sh`
- **Problem Description:** `/exo-scan/frontend/node_modules` does not exist. The Next.js TypeScript compilation, ESLint, Next production build, and live browser behavior against FastAPI have not been verified in this environment.
- **Evidence:** `bash exo-scan/scripts/lint.sh` printed `Skipping Next.js lint (node_modules not installed in exo-scan/frontend)`. Directory inspection confirmed absence of `/exo-scan/frontend/node_modules`.
- **Recommended Fix:** Run `npm ci && npm run lint && npm run build` inside `exo-scan/frontend`, or consolidate onto one canonical frontend stack (see Category `E.8`).
- **Priority:** High

### B.4 PostgreSQL + SQLAlchemy ORM Schema & Alembic Migrations (`0001_initial_schema.py`)
- **Exact File Path:** `/exo-scan/backend/app/db/models.py` (lines 1–81), `/exo-scan/backend/app/db/session.py` (lines 1–53), `/exo-scan/backend/migrations/versions/0001_initial_schema.py`, `/exo-scan/backend/alembic.ini`
- **Problem Description:** PostgreSQL schema, engine helpers, and initial Alembic migration are implemented, but `sqlalchemy`, `alembic`, and `psycopg` are not installed, no Postgres database is running, and migrations have not been tested. Even if provisioned, no service reads or writes these ORM tables (see Category `D.3`).
- **Evidence:** `/health` returns `database_connected: false` (`session.py:43-52` catches `SQLALCHEMY_AVAILABLE == False` / exception); `grep` confirms `AstronomicalTarget` and `ObservationRecord` are never imported in `services/` or `api/routes/`.
- **Recommended Fix:** Either wire service-layer persistence to SQLAlchemy and test against PostgreSQL in CI, or remove unused ORM/Alembic steps from deployment configs so `preDeployCommand` does not fail on unconfigured deployments.
- **Priority:** High

### B.5 Express Server Routes (`server.ts`) Direct Automated Test Coverage
- **Exact File Path:** `/server.ts` (lines 266–915), `/exo-scan/tests/e2e/test_full_pipeline.mjs`
- **Problem Description:** `exo-scan/tests/e2e/test_full_pipeline.mjs` aborted at line 71 on `/health` before testing `/api/targets/*`, `/api/lightcurves/*`, `/api/detection/analyze`, `/api/detection/jobs/:jobId`, `/api/candidates`, `/api/predictions`, `/api/acquisition/*`, or `/api/preprocessing/run`. No unit tests cover `server.ts` route validation, timeouts, or bridge error mapping.
- **Evidence:** `node exo-scan/tests/e2e/test_full_pipeline.mjs` exited at line 71 (`ML artifacts must be trained and ready`).
- **Recommended Fix:** Fix ML artifact provisioning and add API integration tests covering every Express proxy route in `server.ts`, including error cases (`400`, `404`, `422`, `504`).
- **Priority:** Medium

---

## C. Implemented but not scientifically validated

### C.1 Feature Extraction Mismatch Between Training (NASA Archive Fits) and Unseen Star Inference (`koi_impact = None`, `koi_slogg = None`)
- **Exact File Path:** `/exo-scan/backend/app/services/detection_service.py` (lines 66–106), `/exo-scan/research/ml_model_comparison_report.md` (lines 53–54, 78–79)
- **Problem Description:** Track A tabular models were trained using NASA Exoplanet Archive `cumulative` KOI fit parameters (`koi_ror`, `koi_dor`, `koi_impact`, `koi_slogg`, `koi_kepmag`). When running the live detection pipeline on raw photometry via `_build_extracted_signal_features()`, `koi_impact` is hardcoded to `None` (`detection_service.py:99`), and `koi_slogg`/`koi_kepmag` are `None` for any non-KOI star. Because Random Forest and XGBoost heavily depend on `koi_impact` (`0.1781` / `0.1740` importance) and `koi_dor`, unseen-target inference substitutes training-split medians (`koi_impact` median) instead of fitting impact parameter or limb-darkened ingress geometry—causing out-of-distribution drift and systematic score distortion between catalog KOIs and live BLS-extracted signals.
- **Evidence:** `/exo-scan/backend/app/services/detection_service.py:94-106` explicitly sets `"koi_impact": None`, and relies on `TabularFeatureTransformer` median imputation at `ml_inference_service.py:421-424`. No evaluation in `run_experiment.py` or `RESEARCH_RESULTS.md` measures accuracy using BLS-only extracted features on held-out targets.
- **Recommended Fix:** Either train/validate a BLS-only tabular model using solely self-consistent photometric + Gaia/TIC stellar observables extractable from raw light curves (`period`, `duration`, `depth`, `snr`, box-derived `R_p/R_*`, odd-even sigma, secondary eclipse depth, `T_eff`, `R_*`, `M_*`), or estimate transit `b` (`koi_impact`) via ingress/egress duration fitting before inference, and evaluate held-out test metrics on those exact runtime features.
- **Priority:** High

### C.2 Extreme Selection Bias & Unordered Non-Deterministic NASA TAP Cohort Sampling
- **Exact File Path:** `/exo-scan/ml/data/nasa_koi_cohort.py` (lines 46–60, 115–131)
- **Problem Description:**
  1. `fetch_nasa_koi_catalog` executes `select top {limit_per_class * 2} ... from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE')` **without an `ORDER BY` clause**, returning an arbitrary archive row order (`66.8%` positive rate reported in `ml_model_comparison_report.md` vs. ~35.3% true Kepler KOI positive rate) and breaking reproducibility across fresh fetches (`--refresh-data`).
  2. `build_real_lightcurve_cnn_cohort` selects only high-SNR (`>= 12.0`), short-period (`0.6–12.0 d`) targets and downloads only **1 quarter (`max_files=1`)** per star (`nasa_koi_cohort.py:118,141`).
  3. Evaluated CNN cohort size is statistically tiny (`N=16` to `N=28` stars, `Test N=4` to `N=6`), yielding chance-level/worse performance (`Test PR-AUC = 0.4667 [0.3833, 0.8333]`, `ECE = 0.4156`, predicting `3` FP and `2` FN out of `6` test samples in `ml_model_comparison_report.md:64`).
- **Evidence:** `nasa_koi_cohort.py:47-54` lacks `ORDER BY kepoi_name`; `ml_model_comparison_report.md:19-30, 62-68` shows 66.9% tabular positive imbalance and `N=6` CNN test collapse. Additionally, `RESEARCH_RESULTS.md`, `MODEL_EVALUATION.md`, and `ml_model_comparison_report.md` already show contradictory cohort numbers from different undocumented ad-hoc runs (`N=593/28` vs. `N=495/16`).
- **Recommended Fix:** Add deterministic sorting (`ORDER BY kepoi_name`), match empirical class balance or stratified full-catalog download, commit/version exact cohort manifest checksums, stitch multi-quarter Kepler light curves (minimum 4+ quarters) for `N >= 1,000` stars before drawing CNN conclusions, and re-run a single canonical benchmark.
- **Priority:** High

### C.3 CNN Phase-Binning Zero-Fill Ringing Artifact & Amplitude Blindness
- **Exact File Path:** `/exo-scan/ml/preprocessing/cnn_representations.py` (lines 90–109, 149–167)
- **Problem Description:** Empty phase bins in `_bin_phase_series()` are filled with `0.0` (lines 94–95). When single-quarter or longer-period stars leave empty odd or even phase bins inside `[-half_win, +half_win]`, `(o - e) / scale` produces artificial `±1.0` spike artifacts in `odd_even_diff`. Additionally, `_normalize_view()` scales every transit minimum independently to `~ -1.0` (lines 106–108), erasing absolute transit depth and making shallow planetary transits indistinguishable from deep grazing eclipsing binaries unless coupled with auxiliary physical scalars.
- **Evidence:** Code inspection of `cnn_representations.py:90-108, 156-166`.
- **Recommended Fix:** Replace missing-bin `0.0` fill with linear interpolation from neighboring populated bins plus an explicit phase-occupancy mask, and inject log-depth / stellar radius features into the CNN classification head.
- **Priority:** Medium

### C.4 TESS Cross-Mission Exposure in UI Without Cross-Mission Training, Validation, or Cadence Adaptation
- **Exact File Path:** `/exo-scan/backend/app/preprocessing/models.py`, `/exo-scan/backend/app/services/detection_service.py` (lines 112–123), `/src/components/pages/SignalAnalysis.tsx`, `/exo-scan/ml/data/labeling.py`
- **Problem Description:** The UI (`SignalAnalysis.tsx`) and backend API allow selecting `mission="TESS"` and passing detected signals to Kepler-only KOI ML models (`random_forest`, `xgboost`, `logistic_regression`, `cnn_1d`). However:
  1. No TESS dataset (`TOI` catalog or validated cross-mission test set) was ever acquired or evaluated.
  2. Default `detrend_window_cadences=101` equals `~49.5 hr` for 29.4-min Kepler long cadence, but collapses to `~3.37 hr` on 2-min TESS cadences—crushing standard planetary transits.
  3. Default `cadence="long"` filters out TESS 2-minute `_lc.fits` (`exptime < 300s` is classified as `"short"` in `nasa_clients.py:574-582`).
  4. `_estimate_cdpp_ppm` hardcodes `bin_cadences=13` assuming 30-min cadences (`13 * 0.5h = 6.5h`), which corresponds to 26 minutes on TESS 2-min data.
- **Evidence:** `operations.py:529-554` (`bin_cadences=13`), `nasa_clients.py:578-582` (`exptime < 300 -> short`), `detection_service.py:122` (`detrend_window_cadences=101`).
- **Recommended Fix:** Enforce explicit mission-cadence window scaling in hours (e.g., `detrend_window_hours=36.0` -> compute cadences from `median_dt_days`), map TESS default cadence appropriately, block or clearly gate ML vetting classifiers from scoring non-Kepler targets until a cross-mission TESS TOI evaluation benchmark is built and validated.
- **Priority:** High

### C.5 Uncalibrated Scores & Missing Held-Out Probability Calibration (Platt / Isotonic)
- **Exact File Path:** `/exo-scan/ml/experiments/run_experiment.py` (lines 71, 103, 144, 202), `/exo-scan/backend/app/services/ml_inference_service.py` (lines 441–456)
- **Problem Description:** Raw logistic margins, tree vote fractions, and CNN sigmoids trained with inverse class weights (`class_weight="balanced"`, `scale_pos_weight`) produce shifted, uncalibrated ranking scores (e.g., XGBoost threshold tuned on small Val split dropped to `0.1755`). No post-hoc calibration (Platt scaling or isotonic regression on held-out calibration folds) is implemented.
- **Evidence:** `ml_inference_service.py:524` sets `"is_calibrated_probability": False`; `ml_model_comparison_report.md:42` shows operating thresholds spanning `0.1755` to `0.8121`.
- **Recommended Fix:** Add validation-fold probability calibration (`CalibratedClassifierCV` / out-of-fold logistic/isotonic calibrator) if calibrated probability outputs are desired, and ensure threshold tuning uses stratified k-fold CV rather than a single small validation split.
- **Priority:** Medium

---

## D. Not implemented

### D.1 Trained Model Artifacts, Preprocessed ML Datasets, and Experiment Run Outputs on Disk
- **Exact File Path:** `/exo-scan/ml/models/artifacts/` *(missing)*, `/exo-scan/ml/experiments/runs/` *(missing)*, `/exo-scan/data/ml/` *(missing)*, `/.gitignore` (lines 18–22)
- **Problem Description:** Zero trained model files (`.json`, `.pt`, `.pkl`), zero fitted `tabular_transformer.json`, zero `evaluation_report.json` files, and zero cached ML cohort JSONs exist anywhere in the workspace. All documented artifact directories are explicitly ignored in `/.gitignore` lines 18–22 and are not generated during Docker build, Render deploy, or server startup.
- **Evidence:** Directory checks confirmed `/exo-scan/ml/models/artifacts`, `/exo-scan/ml/experiments/runs`, and `/exo-scan/data/ml` do not exist; `/health` reports `"ml_artifacts_ready": false, "available_models": []`; `demo.sh`, `test_full_pipeline.mjs`, and `test_nasa_live.py` all fail due to missing artifacts.
- **Recommended Fix:** Run the reproducible training pipeline after fixing serialization bugs (`Category E.3`), version/distribute vetted production artifacts (via release asset, build step, or object store—or remove `.gitignore` exclusion for the blessed baseline release bundle if intentional), and verify `/health` reports `ml_artifacts_ready: true`.
- **Priority:** Critical

### D.2 TESS Cross-Mission Training / Evaluation Dataset & Adaptation Pipeline
- **Exact File Path:** `/exo-scan/ml/data/` *(Kepler KOI only)*, `/LIMITATIONS.md`, `/RESEARCH_RESULTS.md`
- **Problem Description:** Despite prompt and UI support for `TESS` targets, there is no `nasa_tess_cohort.py` (TOI catalog fetcher, TIC-grouped splitting, TESS SPOC/QLP cadence resampling, or crowding/contamination prior adaptation). Zero TESS stars have been evaluated.
- **Evidence:** Directory inspection of `/exo-scan/ml/data/` shows only `labeling.py`, `nasa_koi_cohort.py`, `splitting.py`.
- **Recommended Fix:** Implement a dedicated TESS TOI catalog + light-curve evaluation benchmark separated from Kepler KOIs, including cadence/baseline normalization before cross-mission inference.
- **Priority:** High

### D.3 Active Database Persistence for Targets, Observations, Jobs, and Predictions
- **Exact File Path:** `/exo-scan/backend/app/db/models.py`, `/exo-scan/backend/app/services/*.py`, `/exo-scan/backend/app/core/jobs.py`
- **Problem Description:** Relational persistence in PostgreSQL is unimplemented in all runtime services (`target_service.py`, `lightcurve_service.py`, `detection_service.py`, `ml_inference_service.py`, `acquisition/service.py`). Every cache/provenance index and job record is stored ephemerally in local filesystem JSON (`data/raw/cache_index.json`, `data/processed/jobs/*.json`) or process memory (`_API_CACHE`, `server.ts` `detectionJobs` Map), which breaks across container restarts, horizontal scaling, and ephemeral hosting (e.g., Render free tier).
- **Evidence:** `grep` across `/exo-scan/backend/app/services` and `/exo-scan/backend/app/api` shows zero imports of `AstronomicalTarget`, `ObservationRecord`, or `get_db_session`. `/server.ts:225` keeps `detectionJobs` purely in an in-memory `Map`, unreachable across restarts.
- **Recommended Fix:** Wire target resolution caching, MAST observation provenance, and async job status persistence to PostgreSQL via `get_db_session()`, or formally drop PostgreSQL/Alembic from deployment specs if single-instance stateless cache is intended.
- **Priority:** High

### D.4 Production Authentication / Rate Limiting / Multi-User Persistence
- **Exact File Path:** `/server.ts`, `/exo-scan/backend/app/main.py`
- **Problem Description:** Unauthenticated public HTTP callers can trigger outbound NASA TAP/MAST requests, disk downloads (up to 20 files/request via FastAPI), and CPU-heavy BLS/ML inference without rate limiting, concurrency quotas, or API authentication. (`POST /api/ml/run` in `server.ts:524` is gated only by `NODE_ENV === 'production'`, not authentication.)
- **Evidence:** Code review of `/server.ts` and `/exo-scan/backend/app/main.py` shows zero rate-limiting middleware or auth dependencies.
- **Recommended Fix:** Add per-IP rate limiting (e.g., SlowAPI / `express-rate-limit`), bounded concurrency semaphores for MAST downloads/BLS jobs, and remove or strictly admin-authenticate any training endpoints.
- **Priority:** Medium

---

## E. Broken or requiring correction

### E.1 Catalog-Seeded Planet Period Sabotages Confirmed-Target Detection (`Kepler-10b` Missed & Replaced with `151.06 d` Companion)
- **Exact File Path:** `/exo-scan/backend/app/services/detection_service.py` (lines 158–164, 265–279), `/exo-scan/backend/app/acquisition/nasa_clients.py` (lines 252–291)
- **Problem Description:** When `period_days is None` (default in detection UI & API), `run_detection_analysis` overwrites blind BLS by picking `target_res.planets[0].pl_orbper_days` from `pscomppars` (`ORDER BY` missing). On `Kepler-10`, `pscomppars` returned `Kepler-10 c` (`P = 151.06 d`) or longer-period planet first rather than `Kepler-10 b` (`P = 0.8375 d`). Passing `period_days=151.06` to a single ~9.7-day Q0 Kepler FITS file (`kplr011904151-2009131105131_llc.fits`) makes phase-folding span 6% of an orbit and fails to detect any transit (`depth_ppm = -4.21, snr = -0.26, signal_detected = False`). Worse, the integration test `test_real_kepler10_full_detection_and_ml_workflow` only asserted `ti["period_days"] > 0.1`, silently missing the fact that `signal_detected` was `False`!
- **Evidence:** Direct live execution in this audit against `Kepler-10` FITS (`kplr011904151-2009131105131_llc.fits`):
  - **Blind BLS (`period_days=None, run_bls_search=True`)**: `method="Box Least Squares (BLS) Search"`, `period_days=0.83679`, `depth_ppm=139.69`, `snr=20.83`, `signal_detected=True`.
  - **`run_detection_analysis("Kepler-10")` flow (picking `planets[0] = 151.06097 d`)**: `method="Known Period + Auto-Aligned Epoch"`, `period_days=151.06097`, `depth_ppm=-4.21`, `snr=-0.26`, `signal_detected=False`.
  - Additionally, line 271 arbitrarily picks `kois[0]` by alphabetical `kepoi_name` rather than matching the detected period (`period_days`).
- **Recommended Fix:** Never override `period_days=None` with `target_res.planets[0]`. Let BLS search find the strongest periodic signal present within `0.48 * time_span_days` of the loaded FITS data, and optionally expose known archive ephemerides only if their period is observable (`period_days <= 0.5 * time_span_days`) and explicitly selected by the user; match `koi_entry` by closest period to the detected transit rather than `kois[0]`.
- **Priority:** Critical

### E.2 Live NASA Integration Test, E2E Pipeline Test, and Demo Script All Fail Immediately
- **Exact File Path:** `/exo-scan/tests/integration/test_nasa_live.py` (line 121), `/exo-scan/tests/e2e/test_full_pipeline.mjs` (line 71), `/exo-scan/scripts/demo.py` (line 106), `/exo-scan/backend/app/services/ml_inference_service.py` (lines 144–149, 268–273)
- **Problem Description:** All three end-to-end verification entrypoints fail because saved ML artifacts do not exist in `exo-scan/ml/models/artifacts/latest/`. Furthermore, `server.ts` blocks `POST /api/ml/run` in production and has no automatic artifact bootstrap path.
- **Evidence:** Exact failing runs in this audit:
  - `RUN_INTEGRATION_TESTS=1 python3 -m unittest discover -s exo-scan/tests/integration -v` -> `FAIL` (`AssertionError: 'unavailable' != 'completed'` at `test_nasa_live.py:121`).
  - `node exo-scan/tests/e2e/test_full_pipeline.mjs` -> `FAIL` (`AssertionError: ML artifacts must be trained and ready (false !== true)` at `test_full_pipeline.mjs:71`).
  - `bash exo-scan/scripts/demo.sh` -> `FAIL` (`ApiDomainError: Saved artifact for model='random_forest' (run_id='latest') was not found.` at `demo.py:106`).
- **Recommended Fix:** Fix serialization bugs (`E.3`), run `train_ml.sh`, persist or bootstrap verified artifacts, and verify `demo.sh`, `test_nasa_live.py`, and `test_full_pipeline.mjs` pass cleanly in CI.
- **Priority:** Critical

### E.3 Fatal Serialization & Silent-Corruption Bugs When `scikit-learn`, `xgboost`, or `torch` Are Installed
- **Exact File Path:**
  - `/exo-scan/ml/models/random_forest.py` (lines 86–104, 203–294)
  - `/exo-scan/ml/models/xgboost_model.py` (lines 102–122, 212–258)
  - `/exo-scan/ml/models/cnn_1d.py` (lines 75–120, 285–408)
- **Problem Description:** When real ML libraries (`scikit-learn`, `xgboost`, `torch`) are installed (such as in `ml/requirements.txt` or production environments), `.fit()` trains library objects (`self._sk_model`, `self._xgb_model`, `self._torch_model`) and **never populates or syncs** the pure-Python weight fields (`self.trees`, `self.w1/b1/w2/b2/w_fc/b_fc`) used by `.save()` and `.load()`:
  1. **Random Forest (`random_forest.py:86-102, 211, 238, 265-294`)**: `.fit()` leaves `self.trees = []`; `.save()` writes `"num_trees": 0, "trees": []`; `.load()` leaves `_sk_model = None` and `trees = []` -> `predict_scores()` **crashes with `ZeroDivisionError`** (`sum(...) / n_trees`), while `predict_scores_with_uncertainty()` silently returns dummy `0.5` (`ensemble_std=0.0, n_estimators=0`).
  2. **XGBoost (`xgboost_model.py:102-120, 227-258`)**: `.fit()` leaves `self.trees = []`; `.save()` writes `"trees": []`; `.load()` leaves `_xgb_model = None` and `trees = []` -> `predict_scores()` silently predicts constant `sigmoid(0.0) = 0.5` for all inputs!
  3. **1D-CNN (`cnn_1d.py:75-118, 353-408`)**: `.fit()` trains `self._torch_model` and never copies `state_dict()` weights into `self.w1/b1/w2/b2/w_fc/b_fc`. `.save()` serializes the **untrained random initialization weights** from `__init__()`! `.load()` then serves completely random predictions in inference without raising any error! (Additionally, note in pure-Python `OneDCNNModel` vs `_Net`, `nn.Sequential` + `MaxPool1d(2)` + `AdaptiveAvgPool1d(1)` matches, so weights *could* be extracted cleanly.)
- **Evidence:** Verified line-by-line in `random_forest.py`, `xgboost_model.py`, and `cnn_1d.py`. Hidden from current unit tests solely because `sklearn`, `xgboost`, and `torch` are absent in this container.
- **Recommended Fix:** Either explicitly serialize/deserialize native library formats (or export `sklearn` CART / `xgb` booster / `torch` tensors directly into the JSON tree/weight schema upon `.fit()` and verify `abs(pred_before_save - pred_after_load) < 1e-6` in automated tests under both pure-Python and library backends).
- **Priority:** Critical

### E.4 Fake UI Fallbacks Mask Missing ML Artifacts in Both Frontends
- **Exact File Path:** `/src/App.tsx` (lines 111–116), `/src/components/pages/AiLab.tsx` (lines 141–149), `/exo-scan/frontend/src/app/ai-lab/page.tsx` (lines 16–18, 54–58)
- **Problem Description:** When `/api/models` and `/api/experiments` return `404 MODELS_NOT_TRAINED` / `EXPERIMENT_NOT_FOUND`:
  - `src/App.tsx:114` catches and ignores errors (`.catch(() => { setModels([]); setMlReport(null); })`).
  - `src/components/pages/AiLab.tsx:141-148` then substitutes 4 **hardcoded fallback model buttons** with `ready_for_inference: true`, misleading users into believing models are trained and ready until submission fails.
  - `exo-scan/frontend/src/app/ai-lab/page.tsx:16-18, 54-58` similarly swallows fetch errors with `.catch(() => {})` and injects a hardcoded `<option value="random_forest">Random Forest</option>`.
- **Evidence:** Direct inspection of `src/App.tsx`, `src/components/pages/AiLab.tsx`, and `exo-scan/frontend/src/app/ai-lab/page.tsx`.
- **Recommended Fix:** Surface an explicit `ErrorBanner` / empty unavailable state when `/api/models` or `/api/experiments` returns `404` or an error, disable the scoring form when `models.length === 0`, and never synthesize fake `ready_for_inference: true` model cards.
- **Priority:** High

### E.5 Broken Production Deployment Configs (`render.yaml`, `exo-scan/backend/Dockerfile`)
- **Exact File Path:** `/render.yaml` (lines 13–36), `/exo-scan/backend/Dockerfile` (lines 9–23)
- **Problem Description:**
  1. `/render.yaml:12,15,26-27` sets `rootDir: exo-scan`, `startCommand: cd backend && uvicorn ...`, and `EXO_SCAN_DATA_DIR: ./data`. After `cd backend`, `./data` resolves to `exo-scan/backend/data` instead of `exo-scan/data`, breaking `targets_seed.json`, raw cache, and processed outputs. Moreover, neither `buildCommand` nor `render.yaml` trains or ships ML artifacts (`ml_artifacts_ready` will be `false`), and `alembic upgrade head` runs even if DB/dependencies misalign.
  2. `/exo-scan/backend/Dockerfile:9-11` installs only `backend/requirements.txt` (omitting `ml/requirements.txt`, including `scipy`, `scikit-learn`, `xgboost`, `torch`, `pyyaml`). Like Render, it copies `/app/ml` without any trained `artifacts/` or `runs/` directories (`ml_artifacts_ready` defaults to `false`), and `CMD` crashes the container completely if `DATABASE_URL` is unset or temporarily unreachable during `alembic upgrade head`.
- **Evidence:** Direct inspection of `/render.yaml` and `/exo-scan/backend/Dockerfile`; checked `exo-scan/backend/app/config.py` relative `EXO_SCAN_DATA_DIR` resolution against `Path.cwd()`.
- **Recommended Fix:** Set `EXO_SCAN_DATA_DIR=/app/data` or `../data` consistently relative to `backend/`; install required ML inference dependencies (or align `requirements.txt` cleanly); copy/verify trained ML artifacts during Docker/Render image build; and guard startup DB migration if persistence is optional.
- **Priority:** Critical

### E.6 Dual Diverging Web Architectures (`Express + CLI/Bridge + Vite` vs. `FastAPI + Next.js`) & Per-Request Subprocess Penalty
- **Exact File Path:** `/package.json`, `/server.ts` (lines 77–206, 281–877), `/src/lib/api.ts`, `/exo-scan/frontend/src/lib/api.ts`, `/exo-scan/frontend/src/app/{analysis,ai-lab,research}/page.tsx`, `/exo-scan/backend/app/main.py`
- **Problem Description:** The repository maintains two incompatible full-stack implementations simultaneously:
  1. **Process/Cache Architecture Flaw (`server.ts`)**: `server.ts` (`"start": "node server.ts"` in root `package.json`) does **not** proxy to `uvicorn`/FastAPI; instead every HTTP request spawns a brand-new `python3 -m app.cli` or `python3 -m app.backend_bridge` child process (`server.ts:78,109,127`). This invalidates FastAPI's in-process model warmup (`warmup_models()` runs nowhere), resets Python's `_API_CACHE` (`core/cache.py`) on every single request, forces cold Python + model JSON parsing on every prediction, and leaves in-memory `detectionJobs` unpersisted across restarts.
  2. **API Contract Divergence**: Express exposes `/api/acquisition/*` and `/api/preprocessing/run`, while FastAPI exposes `/api/v1/acquisition/*` and `/api/v1/preprocessing/run` (plus `/api/detection/*` and `/api/ml/*`).
  3. **Frontend Feature Divergence**: `/exo-scan/frontend/src/app/` (Next.js) is severely feature-stripped compared to `/src/components/pages/` (Vite): Next.js `/analysis/page.tsx` omits ML classification results, uncertainty metrics, signal inspector, and mission/cadence selectors; Next.js `/ai-lab/page.tsx` omits uncertainty metrics, `cnn_1d` light-curve channel submission, and feature-importance/PR charts; Next.js `/research/page.tsx` displays only two static summary paragraphs instead of full metrics tables and splits.
  4. **Default Divergence**: `server.ts:545` defaults `--max-lc-stars-per-class` to `14`, while `run_experiment.py:281` defaults to `16`.
- **Evidence:** Direct comparison of `/server.ts`, `/exo-scan/backend/app/main.py`, `/src/components/pages/{AiLab,SignalAnalysis,ResearchCenter}.tsx`, and `/exo-scan/frontend/src/app/{ai-lab,analysis,research}/page.tsx`.
- **Recommended Fix:** Designate a single authoritative runtime stack (either FastAPI + Next.js or FastAPI proxied by Express SPA, retiring per-request `python3` subprocess spawning in `server.ts`) and align API endpoints and frontend features.
- **Priority:** High

### E.7 Training Script Ignores `baseline_config.yaml`, Leaves Unwired Modules, and Overwrites `runs/latest`
- **Exact File Path:** `/exo-scan/ml/experiments/baseline_config.yaml`, `/exo-scan/ml/experiments/run_experiment.py`, `/exo-scan/ml/preprocessing/lightcurve_prep.py`
- **Problem Description:**
  1. `ml/experiments/baseline_config.yaml` specifies `phase_bins_global: 201`, `phase_bins_local: 61`, `xgboost.n_estimators: 300`, `calibration_bins: 15`, and `pytorch_cnn1d.learning_rate: 0.001`, but `run_experiment.py` never reads YAML (`pyyaml` isn't even used), hardcoding `view_length=64`, `n_estimators=45`, `calibration_bins=8` (`evaluation/metrics.py` default), and `lr in (0.01, 0.02)`.
  2. `ml/preprocessing/lightcurve_prep.py` is dead code relative to both backend and ML pipelines (imported nowhere except its own unit test).
  3. Default `--run-id latest` overwrites prior artifacts in place without run-id aliasing or manifest locking.
- **Evidence:** `grep` confirms zero imports of `baseline_config.yaml` anywhere; `grep` of `lightcurve_prep` matches only `test_preprocessing_pipeline.py` (or unit tests).
- **Recommended Fix:** Load and record hyperparameter/preprocessing configs directly from `baseline_config.yaml` (or delete the stale YAML), archive immutable timestamped `run_id` directories with an explicit `latest` pointer/manifest, and remove unused duplicate preprocessing helpers.
- **Priority:** Medium

### E.8 Security Header Conflict for Embedded Iframe Runtime & Missing Backend Testability
- **Exact File Path:** `/exo-scan/backend/app/main.py` (line 82), `/exo-scan/frontend/next.config.ts`
- **Problem Description:** Both FastAPI (`main.py:82`) and Next.js (`next.config.ts`) send `X-Frame-Options: DENY`, which blocks iframe embedding if deployed inside an iframe preview/container (while root `server.ts` omits it).
- **Evidence:** `exo-scan/backend/app/main.py:82` (`response.headers["X-Frame-Options"] = "DENY"`), plus `next.config.ts`.
- **Recommended Fix:** Make frame embedding policy configurable via environment/CSP `frame-ancestors` rather than unconditionally hardcoding `DENY` across environments that require iframe previews.
- **Priority:** Low

---

## Final Audit Questions — Direct Evidence-Based Answers

### 1. Has any ML model actually been trained?
**No.** In the current repository and container state, **zero ML models are trained**. While model architectures (`LogisticRegressionModel`, `RandomForestModel`, `XGBoostModel`, `OneDCNNModel`) and training scripts (`ml/experiments/run_experiment.py`) exist, no pre-trained weights are present on disk, all training artifacts are gitignored (`/.gitignore:18-22`), and neither the runtime `/health` probe (`ml_artifacts_ready: false, available_models: []`) nor `demo.sh` / `test_full_pipeline.mjs` can perform ML inference. Furthermore, the historical runs referenced in `RESEARCH_RESULTS.md`, `MODEL_EVALUATION.md`, and `ml_model_comparison_report.md` were generated strictly using pure-Python fallbacks, and the real `scikit-learn`/`xgboost`/`torch` `.fit()` code paths contain un-serialized weight bugs (`E.3`) that prevent saved checkpoints from matching trained models if those libraries are installed.

### 2. Where are the trained model artifacts?
**Nowhere on disk.** The expected locations are:
- `/exo-scan/ml/models/artifacts/latest/logistic_regression.json` *(missing)*
- `/exo-scan/ml/models/artifacts/latest/random_forest.json` *(missing)*
- `/exo-scan/ml/models/artifacts/latest/xgboost.json` *(missing)*
- `/exo-scan/ml/models/artifacts/latest/cnn_1d.json` *(missing)*
- `/exo-scan/ml/models/artifacts/latest/tabular_transformer.json` *(missing)*
- `/exo-scan/ml/experiments/runs/latest/evaluation_report.json` *(missing)*
None of these directories (`exo-scan/ml/models/artifacts/`, `exo-scan/ml/experiments/runs/`, `exo-scan/data/ml/`) exist in the repository because they are excluded by `/.gitignore:18-22` and are not generated during setup, Docker build, or server startup.

### 3. What real datasets were used?
- **Currently Active in Live Runtime:**
  - NASA Exoplanet Archive TAP tables (`keplernames`, `pscomppars`, `cumulative`) queried live via HTTPS.
  - NASA MAST CAOM `Kepler` `_llc.fits` light curves downloaded on demand (verified live on `Kepler-10` / `KIC 11904151`, `kplr011904151-2009131105131_llc.fits`), plus 5 starter identifiers in `/exo-scan/data/targets_seed.json`. Raw and processed cache directories (`/exo-scan/data/raw/`, `/exo-scan/data/processed/`) ship empty (`.gitkeep` only).
- **Documented in Historical Research Markdown (Artifacts Not Present on Disk):**
  - Historical reports cite subsets of the NASA Exoplanet Archive `cumulative` KOI table (`N=593` / `495` labeled `CONFIRMED` + `FALSE POSITIVE` KOIs) and `16`–`28` single-quarter Kepler MAST `_llc.fits` curves (`K=1` file per star).
  - **Unit tests (`test_ml_framework.py`, `test_acquisition_mocked.py`)** used **synthetic/mocked fixtures** (`_make_fixture_kois`, synthetic cosine/box dips, mocked JSON payloads).
  - **TESS dataset:** **None used.** Zero real TESS targets or TOI datasets have been acquired, trained on, or evaluated.

### 4. Are the scientific results reproducible?
**Only partially, and the ML benchmark reports are currently NOT reproducible as-written:**
- **Photometric Pipeline (Reproducible):** Given a fixed cached FITS file and `PreprocessingConfig`, the 9-stage preprocessing and blind BLS search are deterministic (`reproducible_exact: True`, verified bit-identical `processed_flux` across repeat runs on live `Kepler-10` Q0 data).
- **ML Benchmarks (NOT Reproducible):**
  1. All experiment outputs, fitted transformers, and cached cohort JSONs (`data/ml/*.json`) are missing from the repository.
  2. `fetch_nasa_koi_catalog` (`ml/data/nasa_koi_cohort.py:47-54`) queries NASA TAP with `SELECT TOP ...` and **no `ORDER BY` clause**, so live archive refreshes are non-deterministic over time/rows and disagree across the repository's own historical reports (`N=593/28` in `ml_model_comparison_report.md` vs. `N=495/16` in `RESEARCH_RESULTS.md`).
  3. `run_experiment.py` ignores `baseline_config.yaml`.
  4. If `scikit-learn`, `xgboost`, or `torch` are installed as listed in `ml/requirements.txt`, serialized `.json` artifacts fail or silently corrupt inference weights (`E.3`).
  5. `detection_service.py:159-163` fails to reproduce Kepler-10b detection (`signal_detected=False`, `depth=-4.21 ppm`) when `target_res.planets[0]` picks `P=151.06 d` over blind BLS (`P=0.83679 d`).

### 5. Is this project ready for public deployment?
**No — critical blockers prevent public deployment.** Specifically:
1. All end-to-end verification suites (`demo.sh`, `test_nasa_live.py`, `test_full_pipeline.mjs`) fail today because zero trained model artifacts exist on disk.
2. Installing production ML dependencies (`ml/requirements.txt`) triggers `ZeroDivisionError` / silent `0.5` or random-weight predictions across `RandomForestModel`, `XGBoostModel`, and `OneDCNNModel` upon save/reload.
3. Confirmed multi-planet detection breaks on `Kepler-10` due to the unguarded `target_res.planets[0]` period override over blind BLS.
4. `render.yaml` (`EXO_SCAN_DATA_DIR: ./data` inside `cd backend`) and `exo-scan/backend/Dockerfile` (missing ML packages, missing artifacts, unguarded `alembic upgrade head`) are misconfigured for out-of-the-box deployment.
5. Production architecture splits two incompatible web stacks (`server.ts` spawning Python CLI subprocesses per HTTP call vs. unverified FastAPI + untested Next.js frontend), leaves PostgreSQL ORM tables unwired, masks missing models with hardcoded UI buttons, and lacks public API rate limiting/auth.
