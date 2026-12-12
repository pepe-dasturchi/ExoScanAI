# EXO-SCAN Independent Scientific & ML Research Audit: Research Results

> **Scientific Validity Notice:** EXO-SCAN's tabular and 1D-CNN outputs are **uncalibrated ranking scores** conditioned on historical archive dispositions (`CONFIRMED` vs `FALSE POSITIVE` in Kepler; `CP`/`KP` vs `FP`/`FA` in TESS). **A high model score or `CONFIRMED_LIKE_SIGNAL` label does not constitute a scientifically confirmed exoplanet.** Planetary confirmation requires independent multi-band/radial-velocity mass constraints or statistical validation accounting for background blends, centroid offsets, and stellar multiplicity.

---

## 1. Executive Summary

An independent end-to-end audit of EXO-SCAN's codebase, cached cohorts, model artifacts (`ml/experiments/runs/latest`), and live NASA Exoplanet Archive / MAST queries reveals a **well-structured software framework with clean star-level (`kepid`) split hygiene**, alongside **several critical scientific, statistical, and cross-mission validity failures** that inflate reported benchmark metrics relative to real-world generalization:

1. **Archive Sampling & Prior Inversion:** `koi_catalog_cohort.json` (`N=500`) was fetched via an unordered `SELECT TOP 500 ... FROM cumulative` query, inverting the natural binary KOI archive prior from **35.3% positive** (`2,402 / 6,814` complete unseen KOIs; `2,748 / 7,587 = 36.2%` overall labeled archive) to **66.8% positive** (`334 CONFIRMED / 166 FALSE POSITIVE`) and biasing toward brighter, early-numbered KOIs.
2. **Severe Generalization Drop on Unseen Kepler Stars:** Evaluated strictly on **6,814 unseen KOIs across 6,058 disjoint Kepler host stars** (natural `35.3%` prior), `latest` **Logistic Regression** collapses from reported Test `PR-AUC = 0.8834` to **`0.4685`** (`FPR = 47.69%`, `2,104` false positives). **XGBoost** drops from `PR-AUC = 0.9547` to **`0.8105`**, and **Random Forest** drops from `0.9288` to **`0.8364`**.
3. **Track B (1D-CNN) Statistical Underpowering & Channel 2 Nyquist Ringing:** The `latest` 1D-CNN (`N=16` stars total: `Train=10, Val=2, Test=4`) reports `PR-AUC = 1.0000`, yet across 5 random seeds on the same 16 stars Test `F1 = 0.6133 ± 0.3804` (`seed=202` collapses to `ROC-AUC = 0.2500`; `seed=999` yields `F1 = 0.0000`). In the earlier `N=28` (`Test=6`) run documented in `exo-scan/research/ml_model_comparison_report.md`, 1D-CNN scored **`PR-AUC = 0.4667, F1 = 0.2857, ECE = 0.4156`**. Moreover, `build_cnn_lightcurve_views` subtracts `odd_local - even_local` without handling empty phase bins (`0.0` default), generating **`±1.0` alternating Nyquist spikes** inside confirmed planet transits (observed in **6 of 16** cohort stars, including `K00830.01`, `K00010.01`, and `K00002.01`).
4. **Train-to-Serve Feature & Ephemeris Shift:** Tabular models rely heavily on upstream Kepler MCMC fit parameters (`koi_ror`, `koi_dor`, `koi_impact`: 64–79% combined tree importance) that are absent in blind BLS detection. Masking unavailable fields (`koi_impact`, `koi_slogg`, `koi_kepmag`, `koi_dor`) doubles Random Forest and XGBoost false positive rates (`12.1% -> 27.3%` and `24.2%`). Meanwhile, `detection_service.py` seeds known `pscomppars` orbital periods for confirmed targets rather than evaluating blind BLS recovery.
5. **Cross-Mission Kepler → TESS Collapse & Recovery via Domain Adaptation:** Applying `latest` Kepler models directly to **2,712 spatially disjoint TESS TOIs (`2,569` unique TICs)** fails (`XGBoost` `CP vs FP` `PR-AUC = 0.4426, ROC-AUC = 0.5688, FPR = 75.9%`). Retraining on the full deterministically ordered Kepler archive using **only physically transferable features + derived `a/R*` and duty cycle** raises `XGBoost` TESS `CP vs FP` performance to **`PR-AUC = 0.7441 (+0.3015), ROC-AUC = 0.8299 (+0.2611), FPR = 14.7%`**. On real TESS 2-minute SPOC FITS light curves (`TIC 142276270` and `TIC 100100827` / WASP-18b), Kepler's default `detrend_window_cadences=101` (`3.37 hr` at 2-min cadence) crushes transit depths by **`88.3%–99.98%`**, whereas cadence adaptation (`29.4-min` binning) restores full transit depth and SNR (`0.6 -> 2,560.6 ppm` on `TIC 142276270`; `1,188.3 -> 10,129.6 ppm` on WASP-18b).

---

## 2. Ten-Dimension Scientific Validity Audit

### 2.1 Dataset Provenance
- **Source Archives:** All tabular and light-curve cohorts originate from legitimate NASA endpoints: the Exoplanet Archive TAP `cumulative` KOI table (`Q1–Q17 DR25+`) and MAST CAOM `Kepler` `_llc.fits` / `TESS` `_lc.fits` time series (`exo-scan/backend/app/acquisition/nasa_clients.py`).
- **Full Archive vs. Cached Cohort Discrepancy:** Live TAP inspection of `cumulative` returned **`9,564` KOIs**: `2,748 CONFIRMED`, `4,839 FALSE POSITIVE`, and `1,977 CANDIDATE`. However, `fetch_nasa_koi_catalog` (`exo-scan/ml/data/nasa_koi_cohort.py:48`) executes `select top {total_limit} ... where koi_disposition in ('CONFIRMED','FALSE POSITIVE')` **with no `ORDER BY` clause**. The cached `exo-scan/data/ml/koi_catalog_cohort.json` (`N=500`) therefore reflects database scan order (low KOI numbers, brighter/earlier targets) rather than a random or stratified archive sample.
- **Seed Target Overlap:** Two of six targets in `exo-scan/data/targets_seed.json` appear in both the tabular (`N=500`) and 1D-CNN (`N=16`) cohorts: `KIC 10666592` (`K00002.01` / HAT-P-7b) and `KIC 11446443` (`K00001.01` / TrES-2b), both placed in the `Train` split under `seed=42`.

### 2.2 Label Quality
- **Policy Soundness:** `exo-scan/ml/data/labeling.py` maps `CONFIRMED -> 1`, `FALSE POSITIVE -> 0`, excludes `CANDIDATE`, and excludes leakage columns (`koi_fpflag_*`, `koi_score`, `koi_pdisposition`).
- **Label Heterogeneity & Edge Cases (`koi_catalog_cohort.json`, `N=500`):**
  - **Informative Missingness:** Among `334 CONFIRMED` KOIs, `0/334` are missing any of the 11 physical features. Among `166 FALSE POSITIVE` KOIs, `5/166` (`3.0%`) are missing `koi_depth`, `koi_model_snr`, `koi_impact`, `koi_ror`, `koi_dor`, `koi_steff`, `koi_slogg`, and `koi_srad` simultaneously (leaving `495` records after filtering null core fields, or `5` skipped during `fetch_nasa_koi_catalog`). Across all `7,587` labeled archive KOIs outside the 500-cohort, `253 FALSE POSITIVE` vs only `2 CONFIRMED` lack core fields.
  - **Residual Flags in Confirmed Planets:** `3/334` `CONFIRMED` records in the cohort carry `koi_fpflag_ss = 1` (significant secondary event, typically bright hot Jupiters with detectable planetary occultations/phase curves), and `7/166` `FALSE POSITIVE` records carry no `koi_fpflag_*` bits (`0,0,0,0`), reflecting RV/imaging follow-up rejections that leave light-curve morphology indistinguishable from planets.
  - **False-Positive Subtype Breakdown (`N=166`):** `koi_fpflag_ss` appears in `106` (`63.9%`), `koi_fpflag_co` (centroid offset) in `88` (`53.0%`), `koi_fpflag_ec` (ephemeris match) in `54` (`32.5%`), and `koi_fpflag_nt` (not transit-like) in `18` (`10.8%`).

### 2.3 Training/Test Leakage & Star-Level Hygiene
- **Zero `kepid` Leakage:** `stratified_group_split` (`exo-scan/ml/data/splitting.py`) correctly groups multi-KOI host stars (`290` single-KOI, `43` 2-KOI, `26` 3-KOI, `9` 4-KOI, `2` 5-KOI stars in `N=500`). Reconstructed `latest` splits (`312 / 82 / 101`) exhibit **`0` `kepid` overlap** across Train/Val/Test, and Track B (`10 / 2 / 4`) exhibits **`0` overlap**.
- **Serving-Time Ephemeris Leakage (`detection_service.py:160-165`):** When analyzing a confirmed planet (`target_res.planets` non-empty), `run_detection_analysis` assigns `period_days = planet.pl_orbper_days` from `pscomppars`, **bypassing blind BLS period selection** during phase-folding while still computing the BLS spectrum for display. Blind BLS (`steps=120`, fixed `2.5 hr` box duration) is only used for unknown targets.
- **Train-to-Serve Feature Leakage / Mismatch:** In `detection_service.py:268-281`, `fetch_kois_for_target` populates `koi_slogg` and `koi_kepmag` from the KOI archive if `kic_id` is in the cumulative table, whereas truly unseen stars (`koi_entry=None`) receive `None` for `koi_impact`, `koi_slogg`, and `koi_kepmag` (and `koi_dor` if stellar mass/radius are missing), forcing median imputation from the `66.8%`-positive training split.

### 2.4 Class Imbalance
- **Prior Distortion:** Natural labeled KOI archive positivity is `36.2%` (`35.3%` across `6,814` unseen complete KOIs). Unordered `top 500` sampling yields `66.8%` positive (`67.0%` Train / `69.5%` Val / `67.3%` Test).
- **Double Weighting:** Models additionally apply inverse-frequency weighting (`LR`), balanced bootstrap weights (`RF`), or `scale_pos_weight = 0.493` (`XGBoost`) on top of an already positive-skewed cohort, pushing predictions up on uncertain examples and degrading precision on natural-prior archives.

### 2.5 False-Positive Behavior
- On the `latest` Test split (`N=101`, `33` FPs):
  - **`koi_fpflag_nt` (non-transit):** `0/2` false positives across all three tabular models (well rejected).
  - **`koi_fpflag_ss` (stellar secondary):** `5/22` (`22.7%`) LR vs `1/22` (`4.5%`) RF & XGBoost.
  - **`koi_fpflag_co` (centroid offset / background EB):** **`6/16` (`37.5%`) LR; `4/16` (`25.0%`) RF & XGBoost.**
  - **`koi_fpflag_ec` (ephemeris match / blend):** **`5/9` (`55.6%`) LR; `3/9` (`33.3%`) RF & XGBoost.**
- Because EXO-SCAN ingests neither pixel-level centroid shifts nor neighbor ephemeris matching, blended background EBs (`co`/`ec`) remain the dominant unresolvable false-positive mode.
- Conversely, XGBoost's volatile high threshold (`0.8507`) rejects **16/68 (`23.5%`) confirmed planets**, including deep short-period hot Jupiters (`K00801.01`, `7,969 ppm`; `K00809.01`, `15,044.5 ppm`; `K00840.01`, `10,858.8 ppm`) and shallow rocky `K00975.01` (`68.9 ppm`).

### 2.6 Model Calibration
- Uncalibrated raw scores exhibit `ECE (10 bins)` of `0.1246` (LR, `LogLoss=0.4103`), `0.0535` (RF, `LogLoss=0.4144`), and `0.0627` (XGBoost, `LogLoss=0.3230`) on `Test N=101`.
- Fitting 2-parameter Platt scaling on `Val N=82` improves LR (`ECE 0.1246 -> 0.0874`, `Brier 0.1138 -> 0.1027`, `LogLoss 0.4103 -> 0.3894`), but **overfits RF and XGBoost** (`RF MCE 0.2628 -> 0.6410`, `Brier 0.0917 -> 0.1014`).
- Under natural-prior shift (`N=6,814` unseen KOIs), calibration degrades sharply across all models: `ECE (10 bins)` rises to **`0.1651` (LR), `0.1870` (RF), and `0.1650` (XGBoost)** (`Brier = 0.2330 / 0.1661 / 0.1709`).

### 2.7 Sensitivity to Noise & Blind BLS Failure Modes
- Injecting Gaussian white noise into `Kepler-10b` (`KIC 11904151`, `P=0.8375 d`, `~150 ppm` rocky planet, `Q0` FITS `kplr011904151-2009131105131_llc.fits`):
  - `0 ppm` added: Blind BLS recovers `P=0.8368 d` (`0.08%` error), `depth=139.7 ppm`, `SNR=20.83` (`detected=True`), though `cnn_1d` scores `0.0036` due to Q0 short baseline (`39/64` empty odd/even local bins).
  - `500 ppm` added: Blind BLS locks onto a spurious period `4.2611 d` (`408.8%` error, `depth=633.9 ppm`, `SNR=5.23`).
  - `>= 1,000 ppm` added: Signal drops below `SNR=5.0` (`4.21` at `1000 ppm`, `3.74` at `5000 ppm`; `detected=False`).
- On `K00830.01` (`P=3.5256 d`, `22,335 ppm`), blind 120-step BLS locks onto the **`3×` period harmonic (`10.5832 d`, `+200.18%` period error)**, causing `cnn_1d` score to drop from `0.6562` (at catalog ephemeris) to **`0.2277`** (misclassified as False Positive).

### 2.8 Preprocessing Artifacts
- **Channel 2 (`odd_even_diff`) Nyquist Ringing (`ml/preprocessing/cnn_representations.py:83-97, 160-171`):** `_bin_phase_series` outputs `0.0` for empty bins. Because odd and even transit cycles populate alternating discrete phase bins in the zoomed `64`-bin `local_view`, `odd_local - even_local` creates artificial `±1.0` spikes inside genuine planet transits (`K00830.01` `ch2[28:36] = [+0.84, -0.911, +1.0, -0.999, +0.987, -0.007, -0.939, +0.863]`, even though physical `odd_depth=20,174 ppm` vs `even_depth=19,117 ppm` differ by only `5.5%`). **6 of 16** CNN cohort entries have `|ch2| > 0.5`; `K00001.01` has `29/64` exact-zero bins in `local_view`.
- **Shallow-Transit Detrending Suppression:** Iterative sigma masking (`detrend_mask_sigma = 3.0`) protects deep transits (`K00830.01` retains `19,644 ppm` even at `win=11`), but fails to mask sub-`3σ` rocky transits: on `Kepler-10b` (`T_dur = 1.81 h`), narrowing the Savitzky-Golay window from `101` (`49.5 h`, `180.4 ppm`) to `21` (`10.3 h`) attenuates depth to `124.3 ppm` (`-31.1%`), and `win=11` (`5.4 h`) crushes depth to **`62.9 ppm` (`-65.1%`)**.

### 2.9 Performance on Previously Unseen Target Stars
- Across **6,814 unseen KOIs (`6,058` unique `kepid`s strictly disjoint from `koi_catalog_cohort.json`)** at the true `35.3%` archive prior:
  - `Random Forest (latest)` generalizes best (`PR-AUC = 0.8364`, `ROC-AUC = 0.9019`, `F1 = 0.7494`, `FPR = 17.77%`).
  - `XGBoost (latest)` achieves `PR-AUC = 0.8105`, `ROC-AUC = 0.8878`, `F1 = 0.7090`, `FPR = 15.55%` (hurt by high threshold `0.8507`, `Recall = 70.61%`).
  - `Logistic Regression (latest)` fails precision (`PR-AUC = 0.4685`, `ROC-AUC = 0.7331`, `Precision = 52.41%`, `FPR = 47.69%`).

### 2.10 Reproducibility
- **Code Execution Determinism:** Re-running `OneDCNNModel` and tabular training on the **exact cached JSON files** with `--seed 42` reproduces weights and predictions **bit-for-bit (`max_abs_diff = 0`)**.
- **Artifact & Config Drift:** Three mutually inconsistent specifications exist in the repository:
  1. `exo-scan/ml/experiments/baseline_config.yaml` (201/61 bins, 300 XGB trees, 15 cal bins, PyTorch CNN `lr=0.001`) is **not read** by `run_experiment.py`.
  2. `exo-scan/research/ml_model_comparison_report.md` reports `run_id="latest"` at `2026-12-07T10:57:40Z` (`--limit-per-class 300 --max-lc-stars-per-class 14`, `593` tabular KOIs, `28` CNN stars).
  3. `exo-scan/ml/experiments/runs/latest/evaluation_report.json` was overwritten at `2026-12-07T17:29:39Z` with `--limit-per-class 250 --max-lc-stars-per-class 8` (`495` tabular KOIs, `16` CNN stars).
- **Upstream Archive Non-Determinism:** Regenerating cohorts from TAP without `ORDER BY kepoi_name` can alter dataset composition across archive updates.

---

## 3. Cross-Mission Generalization: Kepler Training → TESS Evaluation

### 3.1 Separately Constructed TESS Evaluation Dataset
Querying the NASA Exoplanet Archive `toi` table (`tfopwg_disp in ('CP','KP','FP','FA')`, `ORDER BY toi`) returned `2,851` rows (`FP=1,322`, `CP=822`, `KP=609`, `FA=98`). Spatial cross-matching against all `7,587` Kepler KOIs (`|ΔRA| < 0.005°`, `|ΔDec| < 0.005°`) removed **`111` overlapping TESS TOIs (`106 KP + 5 FP`)** to guarantee zero host-star leakage. Excluding `28` rows with missing/non-positive period, duration, or depth left **`2,712` cleanly disjoint TESS TOIs across `2,569` unique TIC stars**:
- **`CP` (TESS-confirmed planets):** `813`
- **`KP` (Previously known non-Kepler planets):** `499`
- **`FP` (False positives):** `1,306`
- **`FA` (False alarms):** `94`

Two evaluation benchmarks were tested: **`TESS_CP_vs_FP`** (`N=2,119`, `38.4%` CP — avoids legacy ground-based giant-planet `KP` bias) and **`TESS_CP+KP_vs_FP+FA`** (`N=2,712`, `48.4%` positive).

### 3.2 Physical & Observational Domain Shift (`Kepler N=7,328` vs `TESS N=2,712`)

| Quantity | Kepler KOI Median `[IQR]` (`p95`) | TESS TOI Median `[IQR]` (`p95`) | Physical Cause |
| :--- | :---: | :---: | :--- |
| **Period (d)** | `7.81` `[2.22, 28.0]` (`359`) | `3.66` `[2.01, 7.54]` (`25.1`) | Short `27.4 d` TESS sector baseline |
| **Duration (hr)** | `3.86` `[2.49, 6.29]` (`16.5`) | `2.65` `[1.81, 3.66]` (`5.96`) | Shorter-period geometric transit bias |
| **Depth (ppm)** | `502` `[183, 2,320]` (`221,000`) | `3,220` `[1,030, 9,270]` (`26,100`) | `6.4×` deeper detection floor (10 cm aperture) |
| **Stellar $T_{\text{eff}}$ (K)** | `5,780` `[5,310, 6,120]` (`6,760`) | `5,780` `[5,030, 6,300]` (`8,350`) | More hot A/F stars in all-sky TESS survey |
| **Stellar $R_\star$ ($R_\odot$)** | `1.00` `[0.829, 1.35]` (`3.25`) | `1.20` `[0.832, 1.69]` (`2.98`) | Subgiant/bright-star Malmquist selection |
| **Magnitude ($K_p$ vs $T_{\text{mag}}$)** | `14.5` `[13.4, 15.3]` (`15.9`) | `10.8` `[9.86, 12.2]` (`13.5`) | `~30×` brighter stars (`Δmag = 3.7`); distinct bandpasses |
| **Missing Catalog Fields** | `0` missing in `7,328` (1 null `Kp`) | Missing `SNR`, `b`, `a/R*`, `Kp`; `250` null `log g`, `142` null `R*` | `toi` lacks MCMC impact/SNR columns |

### 3.3 Catalog Tabular Transfer Results: Naive vs. Domain-Adapted

- **Regime 1 (Naive Transfer of `latest` Kepler Models → TESS):** Missing `koi_model_snr`, `koi_impact`, `koi_dor`, `koi_kepmag` are imputed with `latest` Kepler medians (`66.8%` positive cohort). On `TESS_CP_vs_FP`:
  - `XGBoost`: `PR-AUC = 0.4426`, `ROC-AUC = 0.5688`, `FPR = 75.88%` (`991/1,306` FPs). On `CP+KP vs FP+FA`, `ROC-AUC = 0.4692` (worse than random).
  - `Random Forest`: `PR-AUC = 0.6320`, `ROC-AUC = 0.6996`, `FPR = 81.09%`.
  - `Logistic Regression`: `PR-AUC = 0.6463`, `ROC-AUC = 0.7185`, `FPR = 59.95%`.
- **Regime 2 (Domain-Adapted Shared Physics Training):** Trained on `4,785` deterministically ordered Kepler KOIs (natural prior, star-grouped) using **9 shared/derived features** (`log10(P)`, `duration`, `log10(depth)`, `sqrt(depth/1e6)`, `duty_cycle = dur/(24P)`, Kepler-3rd-law `derived_dor` from `log g` & `R*`, `Teff`, `log g`, `R*`), excluding `SNR`, `impact`, and bandpass magnitude:
  - **`XGBoost_DA` (`TESS_CP_vs_FP`):** **`PR-AUC = 0.7441 (+0.3015)`**, **`ROC-AUC = 0.8299 (+0.2611)`**, **`F1 = 0.6957`**, **`Precision = 0.7363`**, **`FPR = 14.70%` (`5.2×` fewer false positives)**. (Kepler Holdout Test: `PR-AUC = 0.8820`, `ROC-AUC = 0.9398`).
  - **`RandomForest_DA` (`TESS_CP_vs_FP`):** `PR-AUC = 0.7426`, `ROC-AUC = 0.8205`, `F1 = 0.6763`, `FPR = 15.24%`.
  - **`LogisticRegression_DA` (`TESS_CP_vs_FP`):** `PR-AUC = 0.7540`, `ROC-AUC = 0.8071`, `F1 = 0.6740`, `FPR = 34.76%`.
  - On `TESS_CP+KP_vs_FP+FA`, `XGBoost_DA` drops slightly to `PR-AUC = 0.7177, ROC-AUC = 0.7529` because `KP` contains ultra-deep hot Jupiters (`>10,000 ppm`) overlapping Kepler EBs and `FA` contains TESS instrumental artifacts absent from Kepler's astrophysical FP distribution.

### 3.4 Real TESS 2-Minute Light-Curve Acquisition & Preprocessing Validation
Testing MAST SPOC `_lc.fits` time series (`BTJD`, `BJDREF = 2457000.0`, `dt = 2.00 min`) through `NasaDataAcquisitionService` and `PhotometricPreprocessor`:
1. **Cadence Discovery Bug:** Default `CadenceType.LONG` raises `ObservationUnavailableError` on `TIC 142276270` because `_classify_cadence` classifies `exptime < 300s` (`120s`) as `"short"`, requiring `CadenceType.ANY` or `SHORT`.
2. **Naive Fixed-Cadence Detrending Destruction vs. `29.4-min` Cadence Adaptation:**
   - **`TIC 142276270` (`tess2021204101404-s0041-0000000142276270-0212-s_lc.fits`, Sector 41, `18,325` valid cadences):** Naive `detrend_window_cadences=101` (`3.37 hr`) destroys the transit (`depth = 0.6 ppm`, `SNR = 0.0`, `1D-CNN = 0.0000`) and reports mislabeled `26-min` CDPP (`182.14 ppm`). Binning to `29.4-min` Kepler-equivalent cadences (`1,231` points, `w=101 -> 49.5 hr`) restores blind BLS detection (`P = 10.0911 d`, **`depth = 2,560.6 ppm`, `SNR = 17.8`**, true 6.5-hr CDPP `584.62 ppm`).
   - **`TIC 100100827` (WASP-18b, `tess2020238165205-s0029-0000000100100827-0193-s_lc.fits`, Sector 29, `18,161` valid cadences):** Naive `w=101` crushes depth by `-88.3%` (`1,188.3 ppm`, `SNR = 60.5`, `1D-CNN = 0.0077`) vs **`10,129.6 ppm`, `SNR = 286.8`, `1D-CNN = 0.3522`** under `29.4-min` adaptation (`981` points; blind BLS locks onto `2×` alias `1.8836 d`).
