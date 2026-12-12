# EXO-SCAN Engineering & Scientific Changelog

All notable changes, architectural refactoring, scientific remediation, and autonomous model training milestones across **EXO-SCAN** are documented in this file.

---

## [0.2.0] — 2026-12-10: Scientific Remediation, Full-Stack Architecture & Autonomous Training

### Architectural & Codebase Organization
- **Preserved Historical Evidence**: Safely archived pre-refactor model artifacts and experiment runs under `exo-scan/ml/experiments/runs/archive_pre_refactor_20261210/` and `exo-scan/ml/models/artifacts/archive_pre_refactor_20261210/`.
- **Pinned Dependencies**: Generated and pinned full dependency lockfiles in `exo-scan/requirements-lock.txt` and `exo-scan/backend/pyproject.toml` targeting Python 3.11+, NumPy 2.4+, SciPy 1.17+, Scikit-Learn 1.9+, XGBoost 2.1+, PyTorch 2.15+, and Astropy 7.2+.
- **Process Supervisor & Gateway**:
  - Re-architected `/server.ts` to spawn and supervise a persistent `.venv` FastAPI Uvicorn process (`app.main:app`) on an isolated loopback port.
  - Configured graceful POSIX signal forwarding (`SIGTERM`, `SIGINT`, `exit`) to eliminate orphan worker processes.
  - Implemented non-blocking HTTP proxying for all scientific API routes (`/health`, `/api/targets/*`, `/api/lightcurves/*`, `/api/detection/*`, `/api/candidates`, `/api/models`, `/api/predictions`, `/api/experiments`) with automatic fallback to `runBackendBridge`.
- **Database & Migrations**:
  - Maintained strict SQLAlchemy 2.0 ORM mappings in `app.db.models` (`targets`, `observations`, `detection_jobs`, `candidate_dispositions`).
  - Added clean Alembic migration environment (`backend/alembic.ini`, `backend/migrations/versions/0001_initial_schema.py`).
  - Verified environment variable fallback handling for unset or mock `DATABASE_URL`.

### Astrophysical Pipeline Remediation
- **Cadence-Aware Detrending**:
  - Added `detrend_window_hours` physical timescale parameterization (default 48.0 hours).
  - Implemented dynamic cadence scaling (`compute_effective_window_cadences`), automatically adjusting filter windows from Kepler long cadence (~98 cadences) to TESS short cadence (~1,440 cadences).
  - Eliminated the severe transit-attenuation bug on 2-minute TESS light curves where static 101-cadence windows distorted the continuum.
- **Dynamic 6.5-hr CDPP Formulation**:
  - Refactored Combined Differential Photometric Precision calculation to dynamically compute the number of bins spanning 6.5 hours based on observed sampling cadence.
- **Multi-Quarter Light-Curve Stitching**:
  - Implemented `stitch_lightcurves` utility in `app.preprocessing.operations` to concatenate multiple quarterly/sector FITS products into continuous multi-quarter time series with median-aligned baselines.
- **Channel 2 (`odd_even_diff`) Sparse-Bin Interpolation**:
  - Fixed the $\pm 1.0$ Nyquist square-wave ringing artifact where unpopulated phase bins in sparse odd/even folds created false eclipsing-binary spikes.
  - Implemented linear interpolation across adjacent populated bins, neutral zero-clamping for unsampled regions, and $0.35$ attenuation for single-parity bins.

### Machine Learning Framework & Model Training
- **Zero-Leakage Star-Grouped Splitting**:
  - Replaced random sample-level splitting with stratified host-star grouped splitting (`ml.data.splitting.stratified_group_split` on `kepid`).
  - Enforced zero host star overlap across train ($4,785$ KOIs / $4,175$ stars), validation ($1,098$ KOIs / $964$ stars), and test ($1,445$ KOIs / $1,285$ stars).
- **Dual-Track Tabular Framework**:
  - **Track 1 (`tabular_catalog_track`)**: 11 features (`koi_period`, `koi_duration`, `koi_depth`, `koi_model_snr`, `koi_impact`, `koi_ror`, `koi_dor`, `duty_cycle`, `koi_steff`, `koi_slogg`, `koi_srad`, `koi_kepmag`).
  - **Track 2 (`bls_photometric_track`)**: 9 shared physical observables strictly derived from blind light-curve BLS extraction, purging vetting leakages (`koi_model_snr`, `koi_impact`, `koi_kepmag`).
- **Deep Learning 1D-CNN**:
  - Implemented `OneDCNNModel` in PyTorch with Conv1D + MaxPool + BatchNorm + Dropout ($0.2$) + AdamW optimization and loss-weighted BCE.
  - Generated 3-channel phase-folded inputs: Global View (64), Local View (64), and remediated Odd-Even Difference View (64).
- **Autonomous Training Execution (`run_20261210T185652Z_s42`, Seed `42`)**:
  - Trained all 4 model architectures across both tabular tracks and light-curve CNN.
  - Achieved holdout test PR-AUC:
    - Tabular Catalog Track: XGBoost `0.9618` [0.9495, 0.9741], Random Forest `0.9441`, Logistic Regression `0.7377`.
    - BLS Photometric Track: XGBoost `0.9362` [0.9130, 0.9539], Random Forest `0.9288`, Logistic Regression `0.8464`.
    - Lightcurve 1D-CNN Track: Conv1D `0.6766` [0.5408, 0.9014].
- **Platt Probability Recalibration**:
  - Implemented regularized logistic Platt calibrators fitted on the validation partition.
  - Improved Expected Calibration Error (ECE) across all models (e.g. BLS XGBoost ECE improved from $0.0279 \to 0.0186$; CNN ECE improved from $0.3194 \to 0.2294$).
- **Cross-Mission Generalization Benchmark (Kepler $\to$ TESS)**:
  - Constructed independent zero-shot evaluation cohort of $2,712$ TESS Objects of Interest (TOIs) with $107$ Kepler spatial overlap stars excluded.
  - Evaluated BLS models zero-shot on TOIs (CP+KP vs FP+FA): XGBoost achieved PR-AUC `0.7184` and ROC-AUC `0.7511` (CP-only ROC-AUC `0.8046`).
  - Evaluated 1D-CNN zero-shot on 22 real TESS 2-min SPOC FITS curves: achieved PR-AUC `0.7670` [0.5908, 0.9250] and ROC-AUC `0.7000`.
- **Save/Load Serialization Parity**:
  - Verified bit-exact output parity between newly trained in-memory models and reloaded models (`max_abs_diff` $\le 2.22 \times 10^{-16}$).

### Scientific Backend & API Fixes
- **Asynchronous Detection Job Polling**:
  - Implemented 4-stage granular progress tracking (15% target resolution -> 50% preprocessing & BLS -> 82% ML classification -> 100% complete).
  - Maintained in-memory job queue with TTL cleanup and `/api/detection/jobs/:jobId` polling endpoints.
- **Pydantic v2 Error Serialization**:
  - Added `fastapi.encoders.jsonable_encoder` to `RequestValidationError` handlers in `app.core.errors`, preventing `TypeError` 500 internal crashes when `ValueError` instances appear in validator contexts.
- **Prediction Input Source Preservation**:
  - Fixed authoritative `input_source` tracking in `detection_service` so upstream models retain `bls_photometric_9feat_parity` tags without accidental string overrides.

### Frontend & UI Enhancements
- **Research Center**:
  - Added comprehensive benchmark comparison table contrasting the 11-feature Catalog Track against the 9-feature BLS Photometric Track.
  - Integrated Platt calibration diagnostic metrics (Raw vs. Platt ECE and Brier score).
  - Added full Cross-Mission Generalization panel displaying zero-shot TESS benchmark metrics on $2,712$ TOIs and $22$ SPOC FITS curves.
- **AI Lab**:
  - Added interactive track switcher allowing users to toggle between Catalog and BLS Photometric benchmarks.
  - Displayed Platt recalibrated probability estimate alongside raw ranking scores and operating thresholds.
- **Signal Analysis**:
  - Displayed Platt recalibrated probability and confidence badges.
  - Added mission-aware context tags (`S<sector>` for TESS vs. `Q<quarter>` for Kepler).

### Automated Testing & Verification
- **Unit Test Suite**: 26/26 tests passing in `exo-scan/scripts/test.sh`.
- **Live NASA Archive Integration Tests**: Fully passing live HTTPS integration tests querying `Kepler-10` and `TIC 150428135` (TESS) over MAST and TAP.
- **End-to-End HTTP Pipeline Test**: Successfully executed `exo-scan/tests/e2e/test_full_pipeline.mjs`, verifying async jobs, ML predictions, and error handling paths.
- **Seed-42 Reproducibility Verification**: Verified bit-exact reproduction of reference experiment run (`repro_check_s42` produced identical dataset hashes and metrics).
- **Codebase Cleanliness**: Verified clean Python static analysis via Ruff and successful frontend build/typecheck via `compile_applet` and `lint_applet`.
