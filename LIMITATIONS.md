# EXO-SCAN Scientific & Engineering Limitations

> **Operational Boundary:** Predictions produced by EXO-SCAN (`CONFIRMED_LIKE_SIGNAL`, `FALSE_POSITIVE_LIKE`, and `ranking_score`) are uncalibrated ranking indices derived from archive vetting tables and single-quarter/single-sector photometry. They are **not** scientifically confirmed exoplanet discoveries.

---

## 1. Dataset & Sampling Limitations

1. **Unordered Archive Truncation (`nasa_koi_cohort.py:48`):**
   - `fetch_nasa_koi_catalog` queries `select top {total_limit} ... from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE')` **without an `ORDER BY` clause**.
   - Result: `koi_catalog_cohort.json` (`N=500`) captures early-scan KOIs with an inverted **66.8% positive rate** (`334 CONFIRMED / 166 FALSE POSITIVE`), whereas the full labeled archive (`7,587` KOIs) is **36.2% positive** (`35.3%` across `6,814` unseen complete KOIs).
2. **Informative Missingness Shortcut:**
   - In `koi_catalog_cohort.json`, `5/166` (`3.0%`) `FALSE POSITIVE` KOIs vs `0/334` `CONFIRMED` KOIs have null fit parameters (`koi_depth`, `koi_model_snr`, `koi_impact`, `koi_ror`, `koi_dor`, `koi_steff`, `koi_slogg`, `koi_srad`). Across the wider unseen archive, `253` FPs vs only `2` confirmed planets lack core fields. Models cannot assume missingness implies false-positive status during blind BLS inference.
3. **Excluded `CANDIDATE` Population:**
   - `1,977` Kepler `CANDIDATE` KOIs and `4,828` TESS `PC` + `494` `APC` TOIs are excluded from training. Because ambiguous candidates populate the decision boundary most heavily, binary performance on `CONFIRMED` vs `FALSE POSITIVE` overstates triage separability on unvetted discoveries.

---

## 2. Leakage, Train-Serve Skew & Feature Limitations

4. **Train-to-Serve Feature Shift:**
   - Tabular tree models place **64%–79% of total split gain** on upstream Kepler MCMC transit-fit observables (`koi_impact`, `koi_ror`, `koi_dor`: RF sum `0.6429`, XGB sum `0.7892`).
   - During blind BLS inference (`detection_service.py:66-107`), `koi_impact` is always `None`; `koi_slogg` and `koi_kepmag` are `None` for non-KOI targets; and `koi_dor` is `None` unless `pscomppars` stellar mass and radius exist. Masking these 4 fields (`Blind-4`) drops XGBoost `PR-AUC` from `0.9547` to `0.9079` and doubles false positives (`4 -> 8` in XGBoost, `4 -> 9` in RF).
5. **Known-Period Seeding in `detection_service.py:160-165`:**
   - For targets present in `pscomppars`, `run_detection_analysis` seeds `period_days = planet.pl_orbper_days` into `PreprocessingConfig`, bypassing blind BLS period selection during phase folding. End-to-end tests on confirmed planets therefore do not test true blind BLS period recovery.
6. **Absence of Pixel-Level Centroid & Crowding Diagnostics:**
   - Neither Track A nor Track B ingests pixel-level flux-weighted centroids, difference-imaging offsets, or Gaia neighbor crowding metrics. Consequently, **25.0%–37.5%** of `koi_fpflag_co` (centroid offset) and **33.3%–55.6%** of `koi_fpflag_ec` (ephemeris match) false positives survive tabular classification.

---

## 3. Photometric Preprocessing & Signal Processing Limitations

7. **1D-CNN Channel 2 (`odd_even_diff`) Empty-Bin Nyquist Ringing (`cnn_representations.py:83-97, 160-171`):**
   - `_bin_phase_series` returns `0.0` for empty phase bins. In the zoomed `local_view` (`64` bins), sparse odd vs. even transit cadences fall into alternating bins, so `odd_local - even_local` generates **`±1.0` oscillatory spikes** inside real confirmed transits (`6/16` cohort stars have `|ch2| > 0.5`; `K00830.01` exhibits `[+0.84, -0.91, +1.0, -1.0, +0.99, -0.01, -0.94, +0.86]` despite only `5.5%` physical odd-even depth difference).
8. **Amplitude Invariance in 1D-CNN Views:**
   - Channels 0 and 1 normalize transit minimum flux to `-1.0`, erasing absolute depth (`ppm`) and implied $R_p / R_\star$ (`koi_ror`). A `150 ppm` rocky planet and a `150,000 ppm` eclipsing stellar binary look identical in normalized depth unless morphology (`V` vs `U`) or Channel 2 distinguishes them.
9. **Shallow-Transit Detrending Suppression:**
   - Iterative `3σ` masking (`detrend_mask_sigma = 3.0`) protects deep transits (`K00830.01`, `20,000 ppm`), but fails to mask sub-`3σ` shallow transits (`Kepler-10b`, `180 ppm`), causing narrow detrending windows (`win=11` / `5.4 hr`) to crush transit depth by **`-65.1%` (`180.4 -> 62.9 ppm`)**.
10. **Coarse Pure-Python BLS Grid (`operations.py:704-741`):**
    - Without `astropy`, `_bls_period_search_with_spectrum` scans only `120` coarse linear periods with a **fixed `2.5 hr` box duration**. It misses narrow periods (`Kepler-10b` lost completely at `500 ppm` noise, `408.8%` period error), locks onto period harmonics (`K00830.01` `3×` alias `10.5832 d`, causing `1D-CNN` score to fall from `0.6562` to `0.2277`; `WASP-18b` `2×` alias `1.8836 d`), and always reports `2.5 hr` duration on blind runs.
11. **Single-Quarter / Single-Sector Baseline:**
    - `run_detection_analysis` downloads `max_files=1` FITS file (`9.7 d` Q0 or `33.5 d` Q1 in Kepler; `27.4 d` sector in TESS), preventing multi-year stitching needed for long-period or sub-`500 ppm` rocky transits.

---

## 4. Statistical, Calibration & Cross-Mission Limitations

12. **Severe Small-Sample Instability on Track B (`N=16`):**
    - With `Train=10, Val=2, Test=4`, `latest` 1D-CNN threshold tuning on `2` validation stars produces extreme multi-seed variance (`Test F1 = 0.6133 ± 0.3804`; `seed=202` `ROC-AUC = 0.2500`; `seed=999` `F1 = 0.0000`).
13. **Uncalibrated Scores & Prior-Shift Sensitivity:**
    - Scores cannot be interpreted as planet probabilities. When deployed on the natural-prior unseen Kepler archive (`35.3%` positive), `ECE (10 bins)` rises to `0.165–0.187` and `Logistic Regression` false-positive rate spikes to `47.69%`.
14. **Cadence-Hardcoded TESS Incompatibility:**
    - `CadenceType.LONG` rejects TESS `120 s` (`2-min`) SPOC light curves (`ObservationUnavailableError` verified on `TIC 142276270`).
    - Hardcoded `detrend_window_cadences=101` equals `3.37 hr` at TESS `2-min` cadence (obliterating `TIC 142276270` depth by `99.98%` and `WASP-18b` depth by `88.3%`), while `_estimate_cdpp_ppm(..., bin_cadences=13)` mislabels `26-min` noise as `6.5-hr` CDPP.
15. **Kepler ↔ TESS Catalog & Physical Differences:**
    - TESS `toi` lacks `koi_model_snr`, `koi_impact`, `koi_dor`, `koi_ror`, and `koi_kepmag`; TESS `21"` pixels suffer heavier dilution/blending (`6.4×` larger median depth `3,220 vs 502 ppm`; `3.7 mag` brighter median `Tmag 10.8 vs Kp 14.5`); and `KP` / `FA` dispositions introduce hot-Jupiter depth overlap and instrumental false alarms absent from Kepler KOIs.
16. **Pure-Python Fallback Runtime:**
    - In the audited runtime container, `numpy`, `scipy`, `astropy`, `lightkurve`, `scikit-learn`, `xgboost`, `torch`, `fastapi`, and `pyyaml` are **not installed**; all preprocessing and ML training/inference run on pure-Python fallbacks.
