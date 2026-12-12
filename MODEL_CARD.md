# EXO-SCAN Model Card — Exoplanet Transit Vetting Classifiers

Following the standard model documentation framework proposed by Mitchell et al. (2019), this Model Card details the training data, model architectures, intended use, quantitative performance benchmarks, calibration properties, and scientific limitations of the machine learning classifiers implemented in **EXO-SCAN**.

---

## 1. Model Details

- **Model Family**: Astronomical Transit Candidate Classifiers.
- **Implemented Model Architectures**:
  1. `logistic_regression`: L2-regularized linear classification with standardized features.
  2. `random_forest`: Gini impurity ensemble of decorrelated binary decision trees ($N_{\text{est}}=200$, depth $\le 14$, $m_{\text{try}}=\lfloor\sqrt{d}\rfloor$).
  3. `xgboost`: Gradient boosted decision tree ensemble with histogram split-finding and L2 leaf regularization.
  4. `cnn_1d`: 3-channel 1D Convolutional Neural Network (PyTorch) with batch normalization, max pooling, dropout ($p=0.2$), and AdamW optimization.
- **Developer**: EXO-SCAN Computational Astrophysics & ML Research Project.
- **Release Version**: `run_20261210T185652Z_s42` (Benchmark Seed: `42`).
- **License**: Apache 2.0.
- **Dual Runtime Support**: Scikit-Learn / XGBoost / PyTorch standard runtimes + Standalone pure-Python fallback implementations with verified bit-level parity (`max_abs_diff` $\le 2.22 \times 10^{-16}$).

---

## 2. Intended Use

### 2.1 Primary Intended Applications
- **Automated Candidate Triage**: Rapid ranking and prioritization of periodic transit signals detected in large-scale space-photometry archives (Kepler, K2, TESS).
- **False-Positive Vetting Assistance**: Assisting astrophysics researchers in identifying probable eclipsing binaries, background blends, and stellar activity.
- **Computational Astrophysics Education**: Demonstrating photometric reduction, Box Least Squares transit search, and machine learning model validation.

### 2.2 Prohibited & Out-of-Scope Uses
- **Autonomous Planet Confirmation**: Model predictions **must not** be used to claim discovery or confirmation of an exoplanet without independent ground-based or space-based follow-up (high-resolution imaging, radial velocity spectroscopy, or transit timing variations).
- **Extrapolation to Unfiltered Spacecraft Data**: Models require preprocessed, detrended light curves; raw, un-calibrated detector readouts will produce invalid inferences.
- **Safety-Critical or Non-Astronomical Applications**: Strictly prohibited.

---

## 3. Training & Validation Cohorts

### 3.1 Primary Training Dataset (Kepler KOIs)
- **Source**: NASA Exoplanet Archive `cumulative` table.
- **Total Labeled Records**: $7,328$ KOIs across $6,424$ unique host stars (`kepid`).
  - `CONFIRMED` ($y=1$): $2,746$ ($37.47\%$).
  - `FALSE POSITIVE` ($y=0$): $4,582$ ($62.53\%$).
- **Partitioning Strategy**: Stratified host-star grouped split (`kepid`), guaranteeing **zero host star leakage** across splits.
  - **Train**: $4,785$ KOIs ($4,175$ stars; $1,807$ pos / $2,978$ neg).
  - **Validation**: $1,098$ KOIs ($964$ stars; $409$ pos / $689$ neg).
  - **Test**: $1,445$ KOIs ($1,285$ stars; $530$ pos / $915$ neg).
- **Data File SHA-256**: `31042d17e59d8cd9a130aa4e57a913a480216dec6b189e4d620a3ff427379e1d`

### 3.2 1D-CNN Light-Curve Cohort (Kepler FITS)
- **Source**: Calibrated multi-quarter Kepler long-cadence light curves (`_llc.fits`).
- **Total Examples**: $163$ phase-folded 3-channel curves across $150$ unique host stars ($88$ pos / $75$ neg).
  - **Train**: $109$ curves ($98$ stars; $60$ pos / $49$ neg).
  - **Validation**: $22$ curves ($22$ stars; $11$ pos / $11$ neg).
  - **Test**: $32$ curves ($30$ stars; $17$ pos / $15$ neg).
- **Data File SHA-256**: `ad717fa561dcec1c073551da49501d5f3bd835619f14dbe06e376166584cb366`

### 3.3 Independent Cross-Mission Evaluation Cohort (TESS TOIs)
- **Source**: NASA Exoplanet Archive `toi` table.
- **Total Evaluated Records**: $2,712$ clean TOIs ($107$ Kepler spatial overlap stars excluded).
  - `CP` (Confirmed Planet): $813$.
  - `KP` (Known Planet): $499$.
  - `FP` (False Positive): $1,306$.
  - `FA` (False Alarm): $94$.
- **Data File SHA-256**: `e2d5530a20f8e3bb68606facfe63412fb79ef425202a8b0d82e8b6c079096d66`

---

## 4. Quantitative Performance Metrics

All metrics measured on the strictly held-out test partitions ($N_{\text{test}} = 1,445$ for tabular tracks, $N_{\text{test}} = 32$ for CNN). 95% Confidence Intervals derived via 500 bootstrap resamples.

### 4.1 Track 1: Tabular Catalog Track (11 Features)

| Model | Operating Thr. | Test PR-AUC [95% CI] | ROC-AUC | Test F1 | Precision | Recall | Brier Score | Raw ECE | Platt ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.4509 | 0.7377 [0.7028, 0.7749] | 0.8652 | 0.7551 | 0.6261 | 0.9509 | 0.1494 | 0.0793 | 0.0638 |
| **Random Forest** | 0.4140 | 0.9441 [0.9266, 0.9598] | 0.9724 | 0.8942 | 0.8454 | 0.9491 | 0.0606 | 0.0302 | 0.0221 |
| **XGBoost** | 0.3894 | **0.9618** [0.9495, 0.9741] | **0.9797** | **0.9104** | 0.8593 | 0.9679 | **0.0513** | **0.0249** | **0.0195** |

*Confusion Matrix (XGBoost Test)*: $\text{TP}=513, \text{FP}=84, \text{TN}=831, \text{FN}=17$.

### 4.2 Track 2: BLS Photometric Track (9 Features — No Vetting Leakages)

| Model | Operating Thr. | Test PR-AUC [95% CI] | ROC-AUC | Test F1 | Precision | Recall | Brier Score | Raw ECE | Platt ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.6448 | 0.8464 [0.8156, 0.8748] | 0.9277 | 0.8188 | 0.7841 | 0.8566 | 0.1064 | 0.0523 | 0.0275 |
| **Random Forest** | 0.4499 | 0.9288 [0.9072, 0.9466] | 0.9628 | 0.8710 | 0.8189 | 0.9302 | 0.0745 | 0.0342 | 0.0295 |
| **XGBoost** | 0.4406 | **0.9362** [0.9130, 0.9539] | **0.9674** | **0.8730** | 0.8195 | 0.9340 | **0.0698** | **0.0279** | **0.0186** |

*Confusion Matrix (BLS XGBoost Test)*: $\text{TP}=495, \text{FP}=109, \text{TN}=806, \text{FN}=35$.

### 4.3 Track 3: 1D Convolutional Neural Network (PyTorch)

| Metric | Measured Value | 95% Confidence Interval |
| :--- | :---: | :---: |
| **Test PR-AUC** | **0.6766** | $[0.5408, 0.9014]$ |
| **Test ROC-AUC** | **0.6980** | $[0.5373, 0.8353]$ |
| **Test F1 Score** | **0.6667** | $[0.5263, 0.7556]$ |
| **Test Precision** | **0.5600** | $[0.4583, 0.6522]$ |
| **Test Recall** | **0.8235** | $[0.5882, 1.0000]$ |
| **Confusion Matrix** | $\text{TP}=14, \text{FP}=11, \text{TN}=4, \text{FN}=3$ | — |
| **Brier Score (Raw $\to$ Platt)** | $0.2652 \to \mathbf{0.2380}$ | — |
| **ECE (Raw $\to$ Platt)** | $0.3194 \to \mathbf{0.2294}$ | — |

---

## 5. Out-of-Distribution Cross-Mission Benchmarks (Kepler $\to$ TESS)

Evaluated zero-shot on $2,712$ TESS Objects of Interest without re-training:

| Evaluation Track | Model | PR-AUC | ROC-AUC | F1 Score | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **TOI (CP+KP vs. FP+FA)** | BLS Logistic Regression | 0.6928 | 0.6996 | 0.5783 | CP-only ROC: 0.7939 |
| **TOI (CP+KP vs. FP+FA)** | BLS Random Forest | 0.7125 | 0.7188 | 0.6768 | CP-only ROC: 0.7949 |
| **TOI (CP+KP vs. FP+FA)** | BLS XGBoost | **0.7184** | **0.7511** | **0.7058** | CP-only ROC: **0.8046** |
| **TESS SPOC FITS ($N=22$)** | 1D-CNN (PyTorch) | **0.7670** | **0.7000** | **0.7333** | Zero-shot on 2-min cadence |

### Analysis of Domain Adaptation
- The BLS Photometric Track successfully mitigates the catastrophic collapse observed when attempting to transfer Kepler catalog features (which collapsed to PR-AUC $\approx 0.44$ under missing catalog SNR).
- The residual performance gap ($0.9362$ on Kepler $\to 0.7184$ on TESS) reflects real astrophysical domain shift: TESS has larger pixel scale ($21''$ vs $4''$), higher blend rates in dense galactic fields, and shorter observation baselines ($\sim 27.4\text{d}$ vs $4\text{yr}$).

---

## 6. Uncertainty Quantification & Calibration

Every prediction response returns a structured uncertainty dossier:
1. **Decision Margin**: $|s - \tau_{\text{operating}}| \in [0, 1]$.
2. **Shannon Binary Entropy**:
   $$H(s) = -s \log_2(s) - (1-s) \log_2(1-s) \in [0, 1]\text{ bits}$$
3. **Random Forest Ensemble Variance**: Standard deviation $\sigma_{\text{trees}}$ across 200 trees, measuring internal model disagreement.
4. **Confidence Tier**:
   - `high`: Margin $\ge 0.25$ and tree agreement $\ge 75\%$.
   - `moderate`: Margin $\ge 0.10$.
   - `low`: Borderline score lying within $0.10$ of the decision boundary.
5. **Platt Recalibrated Probability**: Calibration adjustment based on validation-fold logistic regression.
6. **Feature Imputation Tracker**: Logs exact feature names substituted with median training values when inputs are incomplete.
