# EXO-SCAN FastAPI Backend API Reference

**Base URL (FastAPI ASGI):** `http://localhost:8000`
**Interactive OpenAPI Docs:** `GET /docs` (Swagger UI) · `GET /redoc` (ReDoc) · `GET /openapi.json`

All endpoints enforce Pydantic v2 request validation, emit structured JSON logs tagged with `X-Request-ID`, use bounded thread pools (`asyncio.to_thread` / `AsyncJobManager`) so archive downloads and FITS processing never block the event loop, and return consistent error envelopes:

```json
{
  "error": {
    "code": "TARGET_NOT_FOUND",
    "message": "No astronomical targets matched query 'Kepler-999999'.",
    "status_code": 404,
    "request_id": "a9c1f024d2b1",
    "details": null
  }
}
```

---

## 1. `GET /health`
Reports service readiness, PostgreSQL connection state, trained ML artifact readiness, and TTL cache statistics.

**Example Request**
```bash
curl -s http://localhost:8000/health
```

**Example Response (`200 OK`)**
```json
{
  "status": "ok",
  "service": "exo-scan-backend",
  "version": "0.2.0",
  "database_connected": false,
  "ml_artifacts_ready": true,
  "available_models": ["logistic_regression", "random_forest", "xgboost", "cnn_1d"],
  "cache_stats": { "entries": 2, "max_entries": 256, "hits": 5, "misses": 2 }
}
```

---

## 2. `GET /api/targets/search`
Searches NASA Exoplanet Archive TAP (`keplernames`, `cumulative`, `pscomppars`) and the local seed catalog. Cached for 10 minutes.

**Query Parameters:** `q` (required, 2–64 chars), `limit` (1–50, default 20)

**Example Request**
```bash
curl -s "http://localhost:8000/api/targets/search?q=Kepler-10&limit=5"
```

**Example Response (`200 OK`)**
```json
{
  "query": "Kepler-10",
  "count": 1,
  "cached": false,
  "results": [
    {
      "canonical_name": "Kepler-10",
      "kic_id": 11904151,
      "kepoi_names": ["K00072.01", "K00072.02"],
      "koi_dispositions": ["CONFIRMED"],
      "planet_count": 3,
      "stellar_teff_k": 5708.0,
      "stellar_radius_solar": 1.065,
      "source": "nasa_exoplanet_archive_tap"
    }
  ]
}
```

---

## 3. `GET /api/targets/{target_id}`
Resolves canonical stellar parameters, confirmed planets, cumulative KOI physical observables (vetting leakage flags excluded), and selective MAST FITS products.

**Example Request**
```bash
curl -s "http://localhost:8000/api/targets/Kepler-10?include_products=true"
```

**Example Response (`200 OK`)**
```json
{
  "target": {
    "canonical_name": "Kepler-10",
    "kic_id": 11904151,
    "ra_deg": 285.679421,
    "dec_deg": 50.241306,
    "stellar_teff_k": 5708.0,
    "planets": [{ "pl_name": "Kepler-10 b", "pl_orbper_days": 0.837491 }]
  },
  "koi_entries": [{ "kepoi_name": "K00072.01", "kepid": 11904151, "koi_disposition": "CONFIRMED", "koi_period": 0.837491 }],
  "observations": [{ "obsid": 234567, "mission": "Kepler", "cadence_type": "long" }],
  "products": [{ "filename": "kplr011904151-2009166043257_llc.fits", "size_bytes": 212480 }],
  "cached": false
}
```

---

## 4. `GET /api/lightcurves/{target_id}`
Selectively downloads (or loads from SHA-256 disk cache) a target's Kepler `_llc.fits` light curve without blocking the ASGI event loop.

**Query Parameters:** `mission` (`Kepler|K2|TESS`), `cadence` (`long|short|any`), `product_filename`, `max_points` (50–10000), `force_refresh`

**Example Request**
```bash
curl -s "http://localhost:8000/api/lightcurves/Kepler-10?mission=Kepler&cadence=long&max_points=1000"
```

**Example Response (`200 OK`)**
```json
{
  "target": { "canonical_name": "Kepler-10", "kic_id": 11904151 },
  "cache_hit": true,
  "provenance": { "filename": "kplr011904151-2009166043257_llc.fits", "sha256": "..." },
  "lightcurve": {
    "filename": "kplr011904151-2009166043257_llc.fits",
    "valid_cadences": 1624,
    "time": [131.512, 131.532],
    "pdcsap_flux": [1039420.1, 1039398.4]
  },
  "available_products": [{ "filename": "kplr011904151-2009166043257_llc.fits" }]
}
```

---

## 5. `POST /api/detection/analyze` & `GET /api/detection/jobs/{job_id}`
Acquires the light curve (if uncached) and executes the 9-stage photometric preprocessing pipeline, iterative Savitzky-Golay detrending, CDPP/MAD diagnostics, BLS transit inspection, and 3-channel CNN feature extraction. Runs asynchronously (`async_mode=true`, returns `202 Accepted`) by default so the server stays non-blocking.

**Example Request (`POST /api/detection/analyze`)**
```bash
curl -s -X POST http://localhost:8000/api/detection/analyze \
  -H "Content-Type: application/json" \
  -d '{"target_id":"Kepler-10","detrend_method":"savgol","detrend_window_cadences":101,"period_days":0.837491,"async_mode":true}'
```

**Example Response (`202 Accepted`)**
```json
{
  "job_id": "4b9e2d10a8c3f112",
  "status": "queued",
  "target": "Kepler-10",
  "status_url": "/api/detection/jobs/4b9e2d10a8c3f112",
  "progress_stage": "queued",
  "created_at_utc": "2026-12-07T16:32:00+00:00"
}
```

Poll status via `GET /api/detection/jobs/4b9e2d10a8c3f112` until `"status": "completed"`, which returns `"result": { "target": ..., "download": ..., "preprocessing": ..., "cnn_lightcurve_channels": ... }`.

---

## 6. `GET /api/candidates`
Queries NASA Exoplanet Archive TAP `cumulative` KOI catalog entries with filtering and pagination.

**Query Parameters:** `disposition` (`ALL|CANDIDATE|CONFIRMED|FALSE POSITIVE`), `min_snr`, `max_period`, `limit` (1–200), `offset`

**Example Request**
```bash
curl -s "http://localhost:8000/api/candidates?disposition=CANDIDATE&min_snr=15&limit=5"
```

**Example Response (`200 OK`)**
```json
{
  "disposition_filter": "CANDIDATE",
  "total_returned": 5,
  "limit": 5,
  "offset": 0,
  "cached": false,
  "candidates": [
    {
      "kepoi_name": "K00008.01",
      "kepid": 5903312,
      "koi_disposition": "CANDIDATE",
      "koi_period": 1.16015,
      "koi_depth": 117.0,
      "koi_model_snr": 15.8
    }
  ]
}
```

---

## 7. `GET /api/models`
Lists trained saved model artifacts (`logistic_regression`, `random_forest`, `xgboost`, `cnn_1d`), selected hyperparameters, operating thresholds, and test evaluation summaries.

**Example Request**
```bash
curl -s "http://localhost:8000/api/models?run_id=latest"
```

**Example Response (`200 OK`)**
```json
{
  "run_id": "latest",
  "count": 4,
  "calibration_disclaimer": "Model outputs are uncalibrated ranking scores conditioned on the labeled KOI cohort (CONFIRMED vs FALSE POSITIVE). They do not represent calibrated Bayesian posterior probabilities of planet existence.",
  "models": [
    {
      "model_name": "random_forest",
      "display_name": "Random Forest",
      "run_id": "latest",
      "backend": "python-cart-rf",
      "artifact_path": "ml/models/artifacts/latest/random_forest.json",
      "ready_for_inference": true,
      "validation_pr_auc": 0.9192,
      "operating_threshold": 0.4112
    }
  ]
}
```

---

## 8. `POST /api/predictions`
Runs live ML inference using saved trained artifacts against either a resolved KOI/target (`kepoi_name` or `target_id`), supplied physical observables (`features`), or 3-channel phase-folded light curves (`lightcurve_channels` for `cnn_1d`).

**Example Request**
```bash
curl -s -X POST http://localhost:8000/api/predictions \
  -H "Content-Type: application/json" \
  -d '{"model_name":"random_forest","run_id":"latest","kepoi_name":"K00072.01"}'
```

**Example Response (`200 OK`)**
```json
{
  "model_name": "random_forest",
  "run_id": "latest",
  "backend": "python-cart-rf",
  "target_identifier": null,
  "kepoi_name": "K00072.01",
  "ranking_score": 0.925,
  "operating_threshold": 0.4112,
  "predicted_label": "CONFIRMED_LIKE_SIGNAL",
  "predicted_class": 1,
  "is_calibrated_probability": false,
  "calibration_disclaimer": "Model outputs are uncalibrated ranking scores conditioned on the labeled KOI cohort (CONFIRMED vs FALSE POSITIVE). They do not represent calibrated Bayesian posterior probabilities of planet existence.",
  "input_source": "nasa_exoplanet_archive_koi_cumulative",
  "artifact_path": "ml/models/artifacts/latest/random_forest.json"
}
```

---

## 9. `GET /api/experiments`
Returns available ML experiment runs and the full saved `evaluation_report.json` with star-grouped split counts, precision/recall/F1/PR-AUC metrics, bootstrap 95% CIs, confusion matrices, and calibration diagnostics.

**Example Request**
```bash
curl -s "http://localhost:8000/api/experiments?run_id=latest"
```

**Example Response (`200 OK`)**
```json
{
  "available_runs": ["latest"],
  "selected_run_id": "latest",
  "report": {
    "schema_version": "1.0",
    "run_id": "latest",
    "seed": 42,
    "tabular_catalog_track": { "split_summary": { "star_overlap_train_test": 0 }, "models": {} },
    "lightcurve_cnn_track": { "split_summary": { "star_overlap_train_test": 0 }, "models": {} }
  }
}
```
