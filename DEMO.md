# EXO-SCAN Technical Demonstration Walkthrough

This technical demonstration verifies the complete end-to-end **EXO-SCAN** signal-to-classification pipeline—target ingestion, 9-stage photometric preprocessing, Box Least Squares (BLS) periodogram search, canonical 3-channel 1D-CNN view extraction, and cached ML vetting with uncertainty reporting.

> **Scientific Scope Note**: In offline mode, photometry uses a deterministic synthetic Kepler FITS fixture paired with **real trained `latest` ML model artifacts** (`exo-scan/ml/models/artifacts/latest/`). Live NASA archive execution uses NASA Exoplanet Archive TAP and MAST CAOM (`DEMO_LIVE=1`). Model outputs are **uncalibrated Kepler KOI ranking scores** (`is_calibrated_probability: false`), not confirmed planetary detections.

---

## 1. Running the Demonstration

### Offline Reproducible Demo (Synthetic FITS + Real `latest` Artifacts)

```bash
bash exo-scan/scripts/demo.sh
```

### Live NASA Archive Demo (Real `Kepler-10` MAST Light Curve + TAP)

```bash
DEMO_LIVE=1 DEMO_TARGET="Kepler-10" bash exo-scan/scripts/demo.sh
```

---

## 2. Verified Walkthrough Output (`bash exo-scan/scripts/demo.sh`)

### Stage 1 — FITS Parsing, 9-Stage Preprocessing & Blind BLS Search

- **Fixture**: `kplr011904151-demo_llc.fits` (injected 1.2% box dip at 3.50 d period; blind BLS detects sub-harmonic at **1.755719 d**)
- **Preprocessing + BLS Runtime**: `1911.434 ms` (pure-Python stdlib engine; faster when Astropy/SciPy are installed)
- **Retention**: `100.0%` (`raw_cdpp_6_5hr_ppm`: `476.01 ppm`, `processed_cdpp_6_5hr_ppm`: `479.92 ppm`)
- **Detected Signal**: `depth_ppm = 11701.55 ppm`, `snr = 187.14`, `signal_detected = true`

### Stage 2 — Canonical CNN Representation & Dual ML Vetting

The 1.17% (~11,700 ppm) transit depth lies in the eclipsing-binary/giant-companion regime of the Kepler KOI cohort, so both classifiers conservatively rank it below their operating thresholds:

| Model (`run_id=latest`) | Ranking Score | Operating Threshold | Predicted Class Label | Uncertainty / CI95 | `is_calibrated_probability` | Cold/Warm Exact Parity |
| --- | --- | --- | --- | --- | --- | --- |
| `random_forest` | `0.622558` | `0.7368` | `FALSE_POSITIVE_LIKE` | `moderate` · CI95 `[0.0, 1.0]` | `false` | `true` |
| `cnn_1d` | `0.043696` | `0.6171` | `FALSE_POSITIVE_LIKE` | `high` | `false` | `true` |

### Stage 3 — Startup Warmup & Inference Cache Benchmark

`app/main.py` runs `warmup_models("latest")` during FastAPI lifespan startup, preloading `tabular_transformer.json` and all 4 model artifacts into the `mtime`-keyed process cache (`_load_cached_model`):

- **Startup Warmup (`logistic_regression`, `random_forest`, `xgboost`, `cnn_1d`)**: `13.281 ms` total
- **Random Forest Latency (Cold -> Warm 10-run Mean)**: `12.532 ms` -> `1.319 ms` (**`9.5x` speedup**)
- **1D-CNN Latency (Cold -> Warm 10-run Mean)**: `10.276 ms` -> `4.153 ms` (**`2.47x` speedup**)

---

## 3. UI & Live API Inspection Flow

1. **Target Search (`/targets`)**: Search `Kepler-10`, `KIC 11904151`, or `KOI-72`; inspects stellar parameters and available MAST light-curve FITS products.
2. **Candidate Catalog (`/candidates`)**: Filter NASA KOIs by disposition (`CONFIRMED`, `FALSE POSITIVE`, `CANDIDATE`), SNR, and orbital period.
3. **Signal Analysis (`/analysis`)**: Submit non-blocking detection jobs (`POST /api/detection/analyze` -> poll `GET /api/detection/jobs/{job_id}`), inspect interactive light curves, BLS periodogram peaks, phase-folded bin profiles, odd/even depth checks, and dual ML predictions.
4. **AI Lab (`/ai-lab`) & Research Center (`/research`)**: Compare `logistic_regression`, `random_forest`, `xgboost`, and `cnn_1d` test PR-AUC / ROC-AUC, threshold selection on held-out Validation splits, star-grouped leakage checks, and calibration caveats.
