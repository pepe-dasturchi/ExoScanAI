# EXO-SCAN System Architecture & Technical Specification

This document provides the formal architectural specification for **EXO-SCAN**, detailing the system components, data flow pipelines, process supervisor models, security boundaries, and storage schemas.

---

## 1. High-Level Architectural Topology

EXO-SCAN is structured as a full-stack, decoupled computational astrophysics application. The system coordinates synchronous UI rendering with long-running, CPU-intensive astronomical data acquisition, photometric reduction, and machine learning inference.

```
                      ┌──────────────────────────────────────────────┐
                      │                 Client Tier                  │
                      │  Next.js (App Router) / React SPA Workbench  │
                      │      Tailwind CSS + Plotly.js + Radix UI     │
                      └──────────────────────┬───────────────────────┘
                                             │ HTTP / JSON
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │            Process Supervisor Tier           │
                      │     Node.js / Express Server (server.ts)     │
                      │  - Security Headers & Input Sanitization    │
                      │  - Persistent FastAPI Worker Supervisor      │
                      │  - Subprocess Bridge Fallback Engine        │
                      │  - Static Asset / SPA Route Serving          │
                      └───────┬──────────────────────────────┬───────┘
                              │ Loopback HTTP (127.0.0.1)    │ CLI Exec
                              ▼                              ▼
             ┌────────────────────────────────┐  ┌───────────────────────────┐
             │       FastAPI Backend API      │  │ Standalone CLI & Fallback │
             │      (app.main:app via .venv)  │  │  (app.cli / bridge_exec)  │
             └───────────────┬────────────────┘  └─────────────┬─────────────┘
                             │                                 │
                             └───────────────┬─────────────────┘
                                             ▼
             ┌───────────────────────────────────────────────────────────────┐
             │            Core Scientific & ML Processing Engine             │
             │                                                               │
             │  1. NASA Data Acquisition Service (TAP + MAST CAOM Clients)   │
             │  2. 9-Stage Photometric Preprocessor (NumPy / Pure-Python)   │
             │  3. Box Least Squares (BLS) Transit Detection Engine          │
             │  4. Canonical 1D-CNN Representation Generator (3-Channel)    │
             │  5. ML Inference Engine (Dual Tabular Tracks + PyTorch CNN)   │
             │  6. Uncertainty Quantification & Platt Recalibrator           │
             └───────────────────────────────┬───────────────────────────────┘
                                             │
                      ┌──────────────────────┴───────────────────────┐
                      ▼                                              ▼
       ┌─────────────────────────────┐                ┌─────────────────────────────┐
       │     Local Storage Tier      │                │   Relational Storage Tier   │
       │ - FITS Raw Cache            │                │ - PostgreSQL 15+            │
       │ - Processed Series & Bins   │                │ - SQLAlchemy 2.0 ORM        │
       │ - ML Artifacts & Manifests  │                │ - Alembic Migrations        │
       └─────────────────────────────┘                └─────────────────────────────┘
```

---

## 2. Component Specifications

### 2.1 Web Frontend Tier
- **Location**: `/exo-scan/frontend` (Next.js 15 App Router production target) and `/src` (Interactive React Vite workbench preview).
- **Core Responsibilities**:
  - Interactive light-curve inspection using Plotly.js (zooming, panning, error bars, phase-folding overlays).
  - Target search with dynamic suggestions and Kepler/TESS resolver status indicators.
  - Asynchronous transit detection job submission and real-time polling (15% -> 50% -> 82% -> 100%).
  - Multi-track ML model comparison dashboard (Catalog Track vs. BLS Photometric Track vs. 1D-CNN).
  - Platt calibration curve visualization, uncertainty gauges, and decision breakdown cards.

### 2.2 Process Supervisor & Gateway (`server.ts`)
- **Location**: `/server.ts`
- **Port**: `3000` (standard dev/prod port).
- **Architecture**:
  - Spawns and supervises a persistent `uvicorn app.main:app` daemon running in the project virtual environment (`exo-scan/.venv`).
  - Implements dynamic port allocation for loopback isolation (`127.0.0.1:<free_port>`).
  - Translates and proxies inbound HTTP requests (`/api/targets/*`, `/api/detection/*`, `/api/predictions`, etc.) directly to the persistent FastAPI worker with configurable deadline timeouts (up to 120s for deep search jobs).
  - Implements a seamless fallback to the command-line bridge (`app.backend_bridge`) if the worker daemon is initializing or restarting.
  - Ensures clean POSIX process lifecycle management (`SIGTERM`, `SIGINT`, `exit`) to guarantee zero orphan processes in container environments.

### 2.3 Scientific Backend API (`exo-scan/backend`)
- **Framework**: FastAPI `>=0.115.0` with Pydantic v2 schemas and structured JSON logging.
- **Routers**:
  - `/api/health`: Comprehensive system readiness, database connectivity, cache inventory, and preloaded ML artifact readiness.
  - `/api/targets`: Astronomical name resolution, TAP table queries (`keplernames`, `pscomppars`, `toi`), and target dossiers.
  - `/api/lightcurves`: Streaming retrieval of downloaded FITS photometric time series, downsampled views, and SHA-256 provenance metadata.
  - `/api/detection`: Synchronous and asynchronous 9-stage photometric processing, BLS transit searching, and job status polling.
  - `/api/candidates`: Filterable NASA Exoplanet Archive KOI cumulative candidates query.
  - `/api/models`: Model metadata registry, operating thresholds, and performance summaries.
  - `/api/predictions`: Live scoring of user-supplied observables, catalog KOIs, or 3-channel phase-folded flux arrays.
  - `/api/experiments`: Historical benchmark reports and dataset manifest exploration.

---

## 3. Detailed Data Flow Pipelines

### 3.1 Astronomical Data Acquisition
1. **Identifier Sanitization**: Target input is validated against strict regex (`^[A-Za-z0-9\s+\-._]{2,64}$`) preventing injection into SQL/ADQL queries or filesystem paths.
2. **Resolver Resolution**:
   - Queries NASA Exoplanet Archive TAP (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`).
   - If Kepler ID (`KIC` or integer) is present, queries `keplernames` and `cumulative`.
   - If TESS ID (`TIC` or `TOI`) is present, queries `toi`.
   - Resolves canonical planetary parameters from `pscomppars`.
3. **MAST Product Lookup**:
   - Queries Barbara A. Mikulski Archive for Space Telescopes (MAST) CAOM API (`https://mast.stsci.edu/api/v0/invoke`).
   - Filters products for light-curve FITS files (`_llc.fits` for Kepler, `_lc.fits` for TESS).
4. **Streaming Download & Provenance**:
   - Downloads over HTTPS with strict host allowlisting (`ALLOWED_DOWNLOAD_HOSTS`).
   - Computes SHA-256 checksum during streaming.
   - Enforces `max_file_size_mb` (default 50MB, rejects raw target pixel bundles).
   - Writes cached FITS to disk with a JSON provenance sidecar storing download timestamps, byte counts, cadences, and mission tags.

### 3.2 9-Stage Photometric Preprocessing & Transit Search
```
Raw FITS -> [1. Quality Filter] -> [2. Gap Audit] -> [3. Normalization]
         -> [4. Outlier Clipping] -> [5. Gap-Aware Detrending] -> [6. CDPP Estimation]
         -> [7. BLS Period Search] -> [8. Phase Folding] -> [9. Odd/Even Diagnostic]
```
1. **Missing Cadence & Quality Filtering**: Evaluates mission bitmask (Kepler `SAP_QUALITY` or TESS `QUALITY`). Filters cosmic ray hits, reaction wheel desaturation events, and safe mode data points.
2. **Gap Audit**: Identifies observation gaps exceeding 3 cadences (~1.5h in Kepler, ~6m in TESS). Splits light curves into continuous observing segments.
3. **Baseline Normalization**: Normalizes raw electron flux (`PDCSAP_FLUX` or `SAP_FLUX`) using robust median or sigma-clipped mean.
4. **Transit-Protecting Outlier Removal**: Uses asymmetric Median Absolute Deviation (MAD) clipping (`sigma_upper=4.5`, `sigma_lower=8.0`) to reject stellar flares and instrumental positive spikes while protecting negative transit dips.
5. **Cadence-Aware Detrending**:
   - Implements physical time window detrending (`detrend_window_hours`, default 48h).
   - Automatically scales window length in cadences: $\approx 98$ cadences for Kepler 29.4-min cadence; $\approx 1,440$ cadences for TESS 2-min cadence.
   - Iterative Savitzky-Golay polynomial filtering masking identified transit regions to prevent transit depth attenuation.
6. **CDPP 6.5-hr Precision**: Dynamically computes Combined Differential Photometric Precision over 6.5-hour transit durations using moving standard deviations of running medians.
7. **Box Least Squares (BLS) Search**: Sweeps frequency grid to identify periodic box-like transit dips, returning best-fit orbital period $P$, transit epoch $T_0$, transit duration $\tau$, depth $\delta$, and Signal-to-Noise Ratio (SNR).
8. **Phase Folding**: Phase-folds detrended flux around identified period and epoch into normalized phase coordinates $[-0.5, 0.5]$.
9. **Odd vs. Even Transit Diagnostic**: Separately folds odd-numbered and even-numbered transit events. Calculates depth difference $\Delta \delta = |\delta_{\text{odd}} - \delta_{\text{even}}|$ to flag eclipsing binary false positives.

### 3.3 ML Representation Construction & Dual-Track Inference
- **Track 1 (`tabular_catalog_track`)**: 11 features (`koi_period`, `koi_duration`, `koi_depth`, `koi_model_snr`, `koi_impact`, `koi_ror`, `koi_dor`, `duty_cycle`, `koi_steff`, `koi_slogg`, `koi_srad`, `koi_kepmag`).
- **Track 2 (`bls_photometric_track`)**: 9 shared physical observables strictly obtainable from blind light-curve BLS extraction:
  $$\mathbf{x}_{\text{BLS}} = [P, \tau, \delta, R_p/R_*, a/R_*, \text{duty\_cycle}, T_{\text{eff}}, \log g, R_*]$$
  Omits catalog vetting leakages (`koi_model_snr`, `koi_impact`, `koi_kepmag`).
- **Track 3 (`lightcurve_cnn_track`)**: 3-channel phase-folded flux representations:
  1. *Global View*: 64 uniformly binned points across the full orbital phase $[-0.5, 0.5]$.
  2. *Local View*: 64 uniformly binned points zoomed into the primary transit window $[-2.5 \tau, +2.5 \tau]$.
  3. *Odd-Even Difference*: 64 points representing difference between odd and even transit events, normalized with sparse-bin linear interpolation.

---

## 4. Dual Runtime Framework (Standard & Pure-Python)

To ensure high-performance production inference alongside zero-dependency resilience, all machine learning modules support dual runtime backends:

| Model | Standard Production Backend | Embedded Zero-Dependency Backend | Artifact Format |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | `scikit-learn` (`LogisticRegression`) | Matrix dot-product + sigmoid vectorization | `.json` / `.joblib` |
| **Random Forest** | `scikit-learn` (`RandomForestClassifier`) | Fast iterative binary decision tree traverser | `.json` / `.joblib` |
| **XGBoost** | `xgboost` (C++ Booster) | High-speed gradient tree ensemble evaluator | `.json` / `.ubj` |
| **1D-CNN** | `torch.nn` (PyTorch AdamW) | Pure-Python 1D-convolution + maxpool + dense head | `.json` / `.pt` |

### In-Memory Artifact Caching
Models are loaded into an in-process thread-safe cache (`ml_inference_service._MODEL_CACHE`) keyed by `(model_name, run_id, artifact_mtime)`. Disk I/O occurs only on initial startup or when artifact files are refreshed, yielding $< 10\text{ms}$ median inference latency.

---

## 5. Relational Database Schema & Alembic Migrations

The relational tier is defined in SQLAlchemy 2.0 (`app.db.models`) and versioned with Alembic (`migrations/versions/0001_initial_schema.py`).

### Schema Definition
1. **`targets`**:
   - `id` (VARCHAR PK)
   - `canonical_name` (VARCHAR, Indexed)
   - `kic_id` (BIGINT, Indexed)
   - `tic_id` (BIGINT, Indexed)
   - `ra_deg`, `dec_deg` (FLOAT)
   - `stellar_teff_k`, `stellar_radius_solar`, `stellar_mass_solar`, `stellar_logg` (FLOAT)
   - `created_at_utc`, `updated_at_utc` (DATETIME)
2. **`observations`**:
   - `id` (VARCHAR PK)
   - `target_id` (VARCHAR FK -> `targets.id`)
   - `mission` (VARCHAR: `Kepler`, `K2`, `TESS`)
   - `cadence` (VARCHAR: `long`, `short`, `fast`)
   - `filename` (VARCHAR)
   - `sha256_hash` (VARCHAR)
   - `valid_cadences` (INTEGER)
   - `quarter_or_sector` (INTEGER)
   - `downloaded_at_utc` (DATETIME)
3. **`detection_jobs`**:
   - `job_id` (VARCHAR PK, Indexed)
   - `target_id` (VARCHAR)
   - `status` (VARCHAR: `queued`, `running`, `completed`, `failed`)
   - `progress_percent` (INTEGER)
   - `progress_stage` (VARCHAR)
   - `progress_detail` (TEXT)
   - `result_json` (JSONB / TEXT)
   - `error_message` (TEXT)
   - `created_at_utc`, `updated_at_utc` (DATETIME)
4. **`candidate_dispositions`**:
   - `id` (VARCHAR PK)
   - `target_id` (VARCHAR FK -> `targets.id`)
   - `kepler_name` / `kepoi_name` / `toi_id` (VARCHAR)
   - `period_days`, `duration_hours`, `depth_ppm` (FLOAT)
   - `ml_ranking_score` (FLOAT)
   - `ml_decision_label` (VARCHAR)
   - `confidence_tier` (VARCHAR)
   - `evaluated_at_utc` (DATETIME)

---

## 6. Security & Sandboxing Architecture

- **Path Confinement**: All file-based operations resolve absolute paths against strict root boundaries using `_confine_path` and `findFileInsideDir`, actively blocking directory traversal (`../`).
- **Network Security**: Archive downloads are restricted to verified HTTPS domains:
  - `archive.stsci.edu`
  - `mast.stsci.edu`
  - `exoplanetarchive.ipac.caltech.edu`
  All other hostnames or non-HTTPS schemes trigger an immediate `ArchiveNetworkError`.
- **Secret Redaction**: Structured logging filters redact connection credentials, passwords, tokens, and session identifiers from all stdout and stderr streams.
- **SQL / ADQL Injection Prevention**: All queries pass through identifier validation (`validate_identifier`) and character escaping (`_escape_adql_literal`).
