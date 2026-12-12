# EXO-SCAN Machine Learning Model Comparison Report

**Experiment Run ID:** `latest` (`2026-12-07T10:57:40Z`, `seed=42`)
**Reproduce Command:**
```bash
PYTHONPATH=exo-scan/backend:exo-scan python3 -m ml.experiments.run_experiment \
  --limit-per-class 300 --max-lc-stars-per-class 14 --seed 42
```

> **Calibration Warning:** Every probability-like output reported below is an **uncalibrated ranking score** conditioned on the labeled KOI subset (`CONFIRMED` vs `FALSE POSITIVE`). These scores must **not** be interpreted as calibrated physical posterior probabilities that a candidate exoplanet exists.

---

## 1. Datasets & Target-Star Splits

All datasets were acquired from official NASA archives (NASA Exoplanet Archive `cumulative` KOI table via TAP and NASA MAST Kepler long-cadence `_llc.fits` files). Splits are strictly grouped by host star (`kepid`):

### Track A — KOI Physical Observables Catalog (Tabular Track)
- **Cohort size:** `593` labeled KOIs across `444` unique Kepler stars (`CANDIDATE` excluded; `koi_fpflag_*`, `koi_score`, `koi_pdisposition` excluded).
- **Train:** `387` KOIs across `288` unique stars (`259` Confirmed / `128` False Positive, positive rate `66.93%`)
- **Validation:** `90` KOIs across `67` unique stars (`60` Confirmed / `30` False Positive, positive rate `66.67%`)
- **Test:** `116` KOIs across `89` unique stars (`74` Confirmed / `42` False Positive, positive rate `63.79%`)
- **Star Overlap Check:** `|Train ∩ Val| = 0`, `|Train ∩ Test| = 0`, `|Val ∩ Test| = 0`

### Track B — Real Preprocessed Kepler `PDCSAP_FLUX` Light Curves (1D-CNN Cohort)
- **Cohort size:** `28` short-period (`0.6–12 d`), high-SNR KOIs across `28` unique Kepler stars downloaded from MAST and processed through the Stage-9 photometric pipeline (`data/raw/` -> `PDCSAP_FLUX` Savitzky-Golay detrended -> 3-channel phase-folded views `[global_64, local_64, odd_even_64]`).
- **Train:** `18` stars (`9` Confirmed / `9` False Positive, `50.0%`)
- **Validation:** `4` stars (`2` Confirmed / `2` False Positive, `50.0%`)
- **Test:** `6` stars (`3` Confirmed / `3` False Positive, `50.0%`)
- **Star Overlap Check:** `|Train ∩ Val| = 0`, `|Train ∩ Test| = 0`, `|Val ∩ Test| = 0`

---

## 2. Track A Results: Physical KOI Tabular Models (Test Split, `N = 116`)

Hyperparameters and classification thresholds (`Val F1` optimal) were chosen **strictly on Validation (`N = 90`)** before single-pass Test evaluation. Uncertainty ranges are `500`-replicate stratified bootstrap `95%` confidence intervals (`[ci95_low, ci95_high]`).

| Model | Selected Val Hyperparams | Val PR-AUC | Test Precision `[95% CI]` | Test Recall `[95% CI]` | Test F1 `[95% CI]` | Test PR-AUC `[95% CI]` | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Baseline) | `C=5.0`, thr=`0.3847` | `0.8870` | `0.8987` `[0.8434, 0.9474]` | `0.9595` `[0.9054, 1.0000]` | **`0.9281`** `[0.8874, 0.9605]` | `0.9446` `[0.8943, 0.9865]` | `0.9311` |
| **Random Forest** (`n=40`) | `max_depth=8`, thr=`0.4112` | `0.9192` | `0.8675` `[0.8111, 0.9333]` | `0.9730` `[0.9324, 1.0000]` | `0.9172` `[0.8774, 0.9542]` | **`0.9781`** `[0.9536, 0.9948]` | **`0.9643`** |
| **XGBoost** (`n=45`) | `depth=5, lr=0.06`, thr=`0.1755` | **`0.9525`** | `0.8111` `[0.7526, 0.8765]` | **`0.9865`** `[0.9595, 1.0000]` | `0.8902` `[0.8506, 0.9250]` | `0.9760` `[0.9550, 0.9914]` | `0.9575` |

### Confusion Matrices & Calibration Diagnostics (Test Split, `N = 116`)

| Model | TP | FP | TN | FN | Brier Score | ECE (10 bins) | Imbalance Weighting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | `71` | `8` | `34` | `3` | `0.0976` | `0.0957` | Inverse class frequency |
| **Random Forest** | `72` | `11` | `31` | `2` | **`0.0705`** | `0.0622` | Balanced bootstrap weights |
| **XGBoost** | `73` | `17` | `25` | `1` | `0.0835` | **`0.0500`** | `scale_pos_weight = 0.494` |

### Feature Signal Analysis (Track A)
- **Tree ensembles (Random Forest & XGBoost)** achieve superior ranking performance (`PR-AUC = 0.9781` and `0.9760`) over Logistic Regression (`0.9446`), capturing nonlinear thresholds on planet-to-star radius ratio `koi_ror` (RF `0.2653`, XGB `0.3709`), scaled semi-major axis `koi_dor` (RF `0.2053`, XGB `0.2703`), and impact parameter `koi_impact` (RF `0.1781`, XGB `0.1740`). Physically, stellar eclipsing binaries and grazing false positives produce anomalous `koi_ror` / `koi_impact` / `koi_dor` combinations.
- **Operating-point sensitivity:** Although XGBoost achieved the highest Validation PR-AUC (`0.9525`) and lowest ECE (`0.0500`), tuning the decision threshold on `N = 90` Validation examples picked `0.1755`, yielding near-ceiling Recall (`0.9865`, only `1` FN) at the cost of `17` False Positives (`F1 = 0.8902`), whereas Logistic Regression's threshold (`0.3847`) retained higher Test `F1` (`0.9281`). Note that overlapping bootstrap 95% CIs (`[0.8874, 0.9605]` vs `[0.8774, 0.9542]`) confirm Track A differences in thresholded F1 are within finite-sample variance, while PR-AUC shows a clear ranking advantage for tree ensembles.

---

## 3. Track B Results: 1D-CNN vs. Tabular Baselines on Real Kepler Light Curves (`Test N = 6`)

All three models below were evaluated on the exact same `6` unseen Test stars from the `28`-star real MAST FITS cohort:

| Model (LC Cohort) | Test Precision `[95% CI]` | Test Recall `[95% CI]` | Test F1 `[95% CI]` | Test PR-AUC `[95% CI]` | CM `(TP, FP, TN, FN)` | Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D-CNN** (`lr=0.01, epochs=35`) | `0.2500` `[0.0000, 0.5000]` | `0.3333` `[0.0000, 1.0000]` | `0.2857` `[0.0000, 0.6667]` | `0.4667` `[0.3833, 0.8333]` | `(1, 3, 0, 2)` | `0.3908` / `0.4156` |
| **Logistic Regression** (LC Cohort) | `1.0000` `[1.0000, 1.0000]` | `1.0000` `[1.0000, 1.0000]` | `1.0000` `[1.0000, 1.0000]` | `1.0000` `[1.0000, 1.0000]` | `(3, 0, 3, 0)` | `0.0263` / `0.1292` |
| **XGBoost** (LC Cohort) | `1.0000` `[0.0000, 1.0000]` | `0.3333` `[0.0000, 1.0000]` | `0.5000` `[0.0000, 1.0000]` | `0.8667` `[0.4778, 1.0000]` | `(1, 0, 3, 2)` | `0.2283` / `0.3970` |

*Note on Test N=6 confidence intervals:* Bootstrap `95%` intervals span `[0.0, 1.0]` / `[0.3833, 0.8333]` because `N = 6` stars provides low statistical power; the `1.0000` cohort score for Logistic Regression reflects easy separability in `koi_ror` on those `3` confirmed vs `3` EB test stars rather than general perfection (compare Track A `N = 116` where LR achieves `PR-AUC = 0.9446`).

---

## 4. Scientific Limitations & Architecture Trade-offs

1. **Sample-Size & Single-Quarter Regimes for Deep Learning (1D-CNN):**
   Training a 1D-CNN from scratch on `18` stars (`Train`) and tuning threshold on `4` stars (`Validation`, where `Val PR-AUC = 0.8333`, `thr = 0.8121`) strongly underperforms tabular models (`Test PR-AUC = 0.4667`, `ECE = 0.4156`), even though training loss monotonically converged (`0.6830 -> 0.3004`). In small-N regimes (`<1,000` stars) with high-variance light-curve morphology and a single Kepler quarter per star, convolutional filters memorize finite-sample noise rather than generalizing V-vs-U ingress profiles or subtle odd-even differences. Production light-curve CNNs (e.g., Shallue & Vanderburg 2018) require multi-quarter stitched curves across ~`10^4` TCEs plus data augmentation (phase mirroring, cadence jitter).
2. **Amplitude Invariance in Normalized Phase-Folded Views:**
   Because `global_view` and `local_view` normalize transit minimum depth to `-1.0`, the 1D-CNN cannot observe *absolute* transit depth or stellar radius (`koi_ror`, `koi_depth`), which in Track A account for `>50%` of XGBoost/Random Forest gain (`koi_ror = 0.3709` because huge `R_p/R_* > 0.2` signals are overwhelmingly stellar companions/EBs). A hybrid architecture concatenating auxiliary stellar/depth metadata (`R_p/R_*`, `b`, `T_eff`) into the CNN dense head is needed to combine morphological and physical priors.
3. **Tabular Dependence on Upstream Catalog Fits:**
   Conversely, Track A tabular features (`koi_ror`, `koi_impact`, `koi_dor`) depend on upstream Kepler transit model fitting; they cannot inspect raw photometric time series for unmodeled secondary eclipses, coherent odd-even depth modulation, or centroid shifts in the light curve itself.
4. **Cohort Scope & Cross-Mission Generalization:**
   These experiments are restricted strictly to labeled Kepler KOIs. Transfer to **TESS** (different pixel scale, crowding/blending priors, `27.4 d` sector baselines, higher contamination false-positive rates) requires domain-shift evaluation and threshold recalibration. **Cross-mission generalization is intentionally deferred pending explicit approval.**

---

## 5. Saved Artifacts

All artifacts below are saved locally (git-ignored) for reproducible inspection:
- Evaluation JSON: `exo-scan/ml/experiments/runs/latest/evaluation_report.json`
- Logistic Regression: `exo-scan/ml/models/artifacts/latest/logistic_regression.json`
- Random Forest: `exo-scan/ml/models/artifacts/latest/random_forest.json`
- XGBoost: `exo-scan/ml/models/artifacts/latest/xgboost.json`
- 1D-CNN: `exo-scan/ml/models/artifacts/latest/cnn_1d.json`
