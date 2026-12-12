# EXO-SCAN Model Evaluation & Calibration Audit

> **Distinction Between Model Predictions and Confirmed Exoplanets:** Every metric below evaluates **uncalibrated binary classification scores** (`CONFIRMED` vs `FALSE POSITIVE` in Kepler KOIs; `CP`/`KP` vs `FP`/`FA` in TESS TOIs). Model predictions are triage/ranking indicators only and **must never be equated with confirmed exoplanet detections**.

---

## 1. Benchmark Cohorts Audited

| Cohort / Split | Dataset Description | Sample Size ($N$) | Unique Stars | Positive Rate | Source / Command |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`latest` Track A (Test)** | Unordered `TOP 500` KOI subset (`Seed=42`) | `101` (`312/82/101`) | `73` (`366` total) | `67.33%` | `latest/evaluation_report.json` |
| **`latest` Track B (Test)** | `PDCSAP_FLUX` FITS subset (`Seed=42`) | `4` (`10/2/4`) | `4` (`16` total) | `50.00%` | `latest/evaluation_report.json` |
| **Doc Report Track A** | Earlier `TOP 600` run (`10:57:40Z`) | `116` (`387/90/116`) | `89` (`444` total) | `63.79%` | `research/ml_model_comparison_report.md` |
| **Doc Report Track B** | Earlier `28`-star FITS run (`10:57:40Z`) | `6` (`18/4/6`) | `6` (`28` total) | `50.00%` | `research/ml_model_comparison_report.md` |
| **Unseen Kepler Archive** | All non-cohort KOIs (`ORDER BY kepoi_name`) | `6,814` | `6,058` | `35.25%` | Live TAP `cumulative` (disjoint `kepid`) |
| **Disjoint TESS `CP vs FP`** | TESS TOIs (`>18"` from Kepler KOIs) | `2,119` | `~2,000+` | `38.37%` | Live TAP `toi` (`CP=813, FP=1306`) |
| **Disjoint TESS Full** | TESS TOIs (`CP+KP` vs `FP+FA`) | `2,712` | `2,569` | `48.38%` | Live TAP `toi` |

---

## 2. Track A Tabular Catalog Model Performance

### 2.1 Reported (`N=101`) vs. Multi-Seed Stability (5 Seeds) vs. Unseen Kepler Stars (`N=6,814`)

| Model | `latest` Test (`N=101`) PR-AUC / ROC / F1 `[Thr]` | 5-Seed Cohort Mean ± SD (`42, 7, 101, 202, 999`) PR-AUC / F1 / Thr | Unseen Archive (`N=6,814`, `35.3%` pos) PR-AUC / ROC / F1 / Prec / Rec / FPR |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | `0.8834` / `0.8757` / `0.9241` `[0.3258]` | `0.8971±0.0083` / `0.9056±0.0215` / `0.3998±0.0895` | **`0.4685`** / `0.7331` / `0.6792` / `0.5241` / `0.9646` / **`47.69%`** |
| **Random Forest** (`n=40`) | `0.9288` / `0.9109` / `0.8837` `[0.7368]` | `0.9484±0.0322` / `0.9143±0.0330` / `0.5168±0.1120` | **`0.8364`** / **`0.9019`** / **`0.7494`** / `0.7089` / `0.7948` / `17.77%` |
| **XGBoost** (`n=45`) | **`0.9547`** / **`0.9225`** / `0.8387` `[0.8507]` | `0.9704±0.0139` / `0.8839±0.0470` / `0.4797±0.2171` | `0.8105` / `0.8878` / `0.7090` / `0.7120` / `0.7061` / **`15.55%`** |

**Key Findings:**
1. **Threshold Instability:** `select_threshold_on_validation` (`ml/evaluation/metrics.py:119`, maximizing F1 over `<=60` Validation bins) swings XGBoost's threshold from **`0.1792` to `0.8507`** (`SD = 0.2171`) across seeds. On `latest`, `thr=0.8507` slashes XGBoost Test recall to **`0.7647` (`16` FN / `68`)** despite achieving the best ranking (`PR-AUC=0.9547`).
2. **Prior Shift Collapse:** On the natural `35.3%` archive (`6,814` unseen KOIs), `Random Forest` outperforms `XGBoost` and `Logistic Regression` on every threshold-independent and thresholded metric, while `Logistic Regression` suffers severe false-positive inflation (`2,104` FPs out of `4,412` negatives).

### 2.2 Train-to-Serve Feature Shift Ablation (`latest` Test, `N=101`)
Simulating live `detection_service.py` execution where archive-fit variables are unavailable (`None` → training median imputation):

| Model | Full 11 Features PR-AUC / F1 / CM `(TP,FP,TN,FN)` | Blind-3 (`-impact, -slogg, -kepmag`) PR-AUC / F1 / CM | Blind-4 (`-impact, -slogg, -kepmag, -dor`) PR-AUC / F1 / CM |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | `0.8834` / `0.9241` `(67,10,23,1)` | `0.8987` / `0.8947` `(68,16,17,0)` | `0.9079` / `0.9007` `(68,15,18,0)` |
| **Random Forest** | `0.9288` / `0.8837` `(57,4,29,11)` | `0.9275` / `0.8855` `(58,5,28,10)` | `0.9184` / `0.9000` `(63,9,24,5)` |
| **XGBoost** | `0.9547` / `0.8387` `(52,4,29,16)` | `0.9403` / `0.8571` `(54,4,29,14)` | **`0.9079`** / `0.8571` `(57,8,25,11)` |

Masking the four MCMC/archive observables cuts XGBoost `PR-AUC` by **`-0.0468`** and **doubles false positives** in both Random Forest (`4 -> 9`, FPR `12.1% -> 27.3%`) and XGBoost (`4 -> 8`, FPR `12.1% -> 24.2%`) because training-split medians from the `66.8%`-positive cohort shift predictions upward.

---

## 3. False-Positive & False-Negative Error Analysis (`latest` Test, `N=101`)

False-positive survival rates on the `33` Test negatives (`FP / Total` per `koi_fpflag_*` category; flags are non-exclusive):

| Model | `koi_fpflag_nt` (Non-Transit, `n=2`) | `koi_fpflag_ss` (Secondary, `n=22`) | `koi_fpflag_co` (Centroid Offset, `n=16`) | `koi_fpflag_ec` (Ephemeris Match, `n=9`) | `no_fpflag` (`n=2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`thr=0.3258`) | `0/2` (`0%`) | `5/22` (`22.7%`) | `6/16` (`37.5%`) | `5/9` (`55.6%`) | `0/2` (`0%`) |
| **Random Forest** (`thr=0.7368`) | `0/2` (`0%`) | `1/22` (`4.5%`) | `4/16` (`25.0%`) | `3/9` (`33.3%`) | `0/2` (`0%`) |
| **XGBoost** (`thr=0.8507`) | `0/2` (`0%`) | `1/22` (`4.5%`) | `4/16` (`25.0%`) | `3/9` (`33.3%`) | `0/2` (`0%`) |

- **Dominant Surviving False Positives:** Background eclipsing binaries (`co`) and flux-contaminated blends (`ec`) require pixel-level centroid shift vetting (`fw_stat` / difference imaging) unavailable in 1D flux or scalar KOI tables.
- **Representative False Negatives:** XGBoost (`thr=0.8507`) rejects genuine confirmed short-period hot Jupiters (`K00801.01`, `P=1.63d`, `7,969 ppm`, score `0.536`; `K00809.01`, `P=1.59d`, `15,044.5 ppm`, score `0.420`; `K00840.01`, `P=3.04d`, `10,858.8 ppm`, score `0.622`) because large depths at short periods overlap eclipsing binary feature regions, as well as shallow rocky `K00975.01` (`68.9 ppm`, score `0.101`).

---

## 4. Calibration Diagnostics & Post-Hoc Recalibration

### 4.1 10-Bin Reliability & Error Metrics (`latest` Test, `N=101`, `67.3%` positive)

| Model | Brier | ECE (8 bins) | ECE (10 bins) | MCE (10 bins) | LogLoss | Platt-Scaled (`Val N=82`) Brier / ECE-10 / MCE-10 / LogLoss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.1138` | `0.1115` | `0.1246` | `0.3345` | `0.4103` | **`0.1027`** / **`0.0874`** / **`0.2673`** / **`0.3894`** (`a=1.004, b=0.366`) |
| **Random Forest** | **`0.0917`** | `0.0697` | **`0.0535`** | **`0.2628`** | `0.4144` | `0.1014` / `0.0986` / `0.6410` / `0.4447` (`a=1.807, b=-0.754`) |
| **XGBoost** | `0.0999` | **`0.0519`** | `0.0627` | `0.4437` | **`0.3230`** | `0.1053` / `0.0627` / `0.5048` / `0.3371` (`a=1.197, b=-0.192`) |

**Empirical Reliability Pattern (10 bins `[conf -> emp]`):**
- In mid-probability bins (`0.4–0.6`), all three models **underpredict empirical positivity** because inverse class-frequency weighting drags scores downward (`LR` bin `[0.5, 0.6)`: conf `0.554` vs emp `0.889`; `RF` bin `[0.5, 0.6)`: conf `0.553` vs emp `0.800`; `XGB` bin `[0.5, 0.6)`: conf `0.556` vs emp `1.000`).
- Fitting 2-parameter Platt scaling on only `N=82` Validation rows improves LR but **overfits tree ensembles**, inflating RF `MCE` from `0.2628` to `0.6410`.
- On the unseen `N=6,814` natural-prior archive (`35.3%` positive), **ECE-10 degrades by `2.6×–3.5×`**: `0.1651` (LR, `Brier=0.2330`), `0.1870` (RF, `Brier=0.1661`), `0.1650` (XGBoost, `Brier=0.1709`).

---

## 5. Track B (1D-CNN) Evaluation & Small-Sample Variance

- **`latest` Run (`N=16`: `Train=10, Val=2, Test=4`):** Threshold `0.6171` equals the exact score of the sole positive Validation star (`K00128.01`: `0.6171`; `K00774.01`: `0.0722`). On `N=4` Test stars (`K00830.01`: `0.6562`, `K00010.01`: `0.6995`, `K00832.01`: `0.4948`, `K00742.01`: `0.0112`), `latest` reports `PR-AUC=1.0000`, `F1=1.0000`, `ECE=0.2876`. Notice `logistic_regression_cohort` on the exact same `N=4` test split achieved `PR-AUC=1.0000` yet `F1=0.0000` (`TP=0, FN=2`) due to `N_val=2` threshold `0.8120`.
- **5-Seed Variance on `N=16` Cohort (`seeds = 42, 7, 101, 202, 999`):**
  - `seed=42`: `PR-AUC=1.0000, ROC=1.0000, F1=1.0000`
  - `seed=7`: `PR-AUC=1.0000, ROC=1.0000, F1=1.0000`
  - `seed=101`: `PR-AUC=0.8333, ROC=0.7500, F1=0.6667`
  - `seed=202`: **`PR-AUC=0.5000, ROC=0.2500, F1=0.4000`** (worse than random)
  - `seed=999`: `PR-AUC=1.0000, ROC=1.0000`, **`F1=0.0000`** (`N_val=2` threshold `0.6498` missed both positives)
  - **Mean ± SD:** `PR-AUC = 0.8667 ± 0.1944`, `ROC-AUC = 0.8000 ± 0.2915`, `F1 = 0.6133 ± 0.3804`.
- **Documented `N=28` (`Test=6`) Run (`ml_model_comparison_report.md`):** `1D-CNN` obtained `PR-AUC = 0.4667` (`95% CI [0.3833, 0.8333]`), `F1 = 0.2857` (`[0.0000, 0.6667]`), `ECE = 0.4156`, underperforming `Logistic Regression` (`PR-AUC=1.0000`) and `XGBoost` (`PR-AUC=0.8667`).

---

## 6. Cross-Mission Kepler → TESS Generalization Benchmark

Evaluated on **2,712 spatially disjoint TESS TOIs** (`TESS_CP_vs_FP`: `N=2,119`, `38.4%` CP; `TESS_CP+KP_vs_FP+FA`: `N=2,712`, `48.4%` positive):

| Evaluation Subset | Regime & Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Confusion Matrix `(TP,FP,TN,FN)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TESS_CP_vs_FP` | **Naive** `LR (latest)` | `0.6463` | `0.7185` | `0.4536` | `0.7995` | `0.5788` | `59.95%` | `(650, 783, 523, 163)` |
| `TESS_CP_vs_FP` | **Naive** `RF (latest)` | `0.6320` | `0.6996` | `0.4024` | `0.8770` | `0.5516` | `81.09%` | `(713, 1059, 247, 100)` |
| `TESS_CP_vs_FP` | **Naive** `XGB (latest)` | `0.4426` | `0.5688` | `0.3950` | `0.7958` | `0.5279` | `75.88%` | `(647, 991, 315, 166)` |
| `TESS_CP_vs_FP` | **Adapted** `LR_DA` | **`0.7540`** | `0.8071` | `0.5865` | **`0.7921`** | `0.6740` | `34.76%` | `(644, 454, 852, 169)` |
| `TESS_CP_vs_FP` | **Adapted** `RF_DA` | `0.7426` | `0.8205` | `0.7221` | `0.6359` | `0.6763` | `15.24%` | `(517, 199, 1107, 296)` |
| `TESS_CP_vs_FP` | **Adapted** `XGB_DA` | `0.7441` | **`0.8299`** | **`0.7363`** | `0.6593` | **`0.6957`** | **`14.70%`** | `(536, 192, 1114, 277)` |
| `TESS_CP+KP_vs_FP+FA` | **Naive** `XGB (latest)` | `0.4785` | `0.4692` | `0.4371` | `0.6334` | `0.5173` | `76.43%` | `(831, 1070, 330, 481)` |
| `TESS_CP+KP_vs_FP+FA` | **Adapted** `XGB_DA` | `0.7177` | **`0.7529`** | **`0.7382`** | `0.5114` | `0.6042` | **`17.00%`** | `(671, 238, 1162, 641)` |

*(Reference Kepler Holdout Test `N=1,445` for Domain-Adapted models: `LR_DA` `PR-AUC=0.8196 / ROC=0.9062`; `RF_DA` `0.8760 / 0.9363`; `XGB_DA` `0.8820 / 0.9398`.)*

---

## 7. Real Light-Curve Stress Tests & Preprocessing Ablations

1. **White-Noise Injection + Blind BLS (`Kepler-10b`, `KIC 11904151`, `P=0.8375 d`, `~150 ppm`):**
   - `0 ppm`: BLS `P=0.8368 d` (`0.08%` err), `depth=139.7 ppm`, `SNR=20.83`, `detected=True`, `cnn=0.0036`.
   - `500 ppm`: BLS `P=4.2611 d` (`408.8%` err), `depth=633.9 ppm`, `SNR=5.23`, `detected=True`, `cnn=0.0013`.
   - `1,000 ppm`: BLS `P=1.2939 d` (`54.5%` err), `SNR=4.21`, **`detected=False`**.
   - `5,000 ppm`: BLS `P=3.2274 d` (`285.4%` err), `SNR=3.74`, **`detected=False`**.
2. **Detrending Window Suppression (`Kepler-10b`, `T_dur=1.81 hr`):**
   - `win=101` (`49.5 h`): `depth=180.4 ppm`, `SNR=23.61`.
   - `win=21` (`10.3 h`): `depth=124.3 ppm` (`-31.1%`), `SNR=16.07`.
   - `win=11` (`5.4 h`): `depth=62.9 ppm` (`-65.1%`), `SNR=8.01`.
3. **Real TESS 2-Min Cadence Adaptation (`TIC 142276270` & `WASP-18b`):**
   - `TIC 142276270` (`dt=2.0m`): Naive `win=101` (`3.37h`) → `depth=0.6 ppm`, `SNR=0.0`, `CNN=0.0000` vs Adapted `29.4m` (`w=101 -> 49.5h`) → **`depth=2,560.6 ppm`, `SNR=17.8`**, blind BLS `P=10.0911 d`.
   - `TIC 100100827` (WASP-18b, `dt=2.0m`): Naive `win=101` (`3.37h`) → `depth=1,188.3 ppm`, `SNR=60.5`, `CNN=0.0077` vs Adapted `29.4m` → **`depth=10,129.6 ppm`, `SNR=286.8`, `CNN=0.3522`** (blind BLS hit `2×` alias `1.8836 d`).
