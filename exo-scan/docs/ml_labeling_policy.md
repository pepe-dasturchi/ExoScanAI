# EXO-SCAN Labeling Policy & Data Leakage Prevention

**Source Catalog:** NASA Exoplanet Archive Q1–Q17 DR25+ Cumulative Kepler Object of Interest (KOI) Table (`cumulative` via TAP).

## 1. Binary Classification Mapping (`koi_disposition`)

Each Threshold Crossing Event (TCE) identified by `kepoi_name` is mapped strictly from its archival `koi_disposition` vetted status:

| Archival `koi_disposition` | ML Label | Included | Scientific Rationale |
| :--- | :---: | :---: | :--- |
| `CONFIRMED` | `1` (Planet) | Yes | Independently validated or statistically confirmed planetary transit. |
| `FALSE POSITIVE` | `0` (Non-Planet) | Yes | Vetted as eclipsing binary (`koi_fpflag_ss`), centroid offset/background EB (`koi_fpflag_co`), ephemeris contamination (`koi_fpflag_ec`), or non-transit-like instrumental artifact (`koi_fpflag_nt`). |
| `CANDIDATE` | — | **Excluded** | Unresolved disposition; neither confirmed planetary nor confirmed false positive. Excluding candidates prevents injecting unverified label noise into training and evaluation. |

## 2. Anti-Leakage Feature Exclusions

The NASA KOI table includes human-vetting / pipeline disposition columns that directly encode the answer or downstream Robovetter triage outputs. **All of the following columns are strictly prohibited from model inputs:**

- `koi_disposition` (ground-truth label source)
- `koi_pdisposition` (preliminary pipeline disposition)
- `koi_score` (Robovetter disposition probability score computed from vetting tests)
- `koi_fpflag_nt` (Not Transit-Like Flag)
- `koi_fpflag_ss` (Stellar Eclipse / Significant Secondary Flag)
- `koi_fpflag_co` (Centroid Offset Flag)
- `koi_fpflag_ec` (Ephemeris Match Indicates Contamination Flag)

Models trained on the **Tabular KOI Track** receive only the 11 physical transit and stellar observables:
`koi_period`, `koi_duration`, `koi_depth`, `koi_model_snr`, `koi_impact`, `koi_ror`, `koi_dor`, `koi_steff`, `koi_slogg`, `koi_srad`, and `koi_kepmag`.

Models trained on the **1D-CNN Light-Curve Track** receive only phase-folded, preprocessed Kepler `PDCSAP_FLUX` arrays centered using ephemeris `(koi_period, koi_time0bk, koi_duration)`:
1. `global_view` (64-bin full orbital phase `[-0.5, +0.5]`)
2. `local_view` (64-bin transit-centered zoom `[-2.5 * duration, +2.5 * duration]`)
3. `odd_even_diff` (64-bin signed difference `local_odd - local_even`)

## 3. Target-Star Group Splitting (`kepid`)

Multi-planet host stars (e.g., Kepler-10, Kepler-11, Kepler-90) host multiple KOIs sharing the same Kepler Input Catalog host star (`kepid`) and identical stellar parameters (`koi_steff`, `koi_slogg`, `koi_srad`, `koi_kepmag`) as well as identical background/quarterly systematics.

Splitting randomly at the KOI level would leak host-star and systematics identity between training and evaluation. Therefore:

- All splits (`Train ~65% / Validation ~15% / Test ~20%`) are constructed via **stratified group splitting grouped by `kepid`** (`ml/data/splitting.py`).
- Every split run programmatically asserts zero `kepid` overlap across `(Train ∩ Val)`, `(Train ∩ Test)`, and `(Val ∩ Test)`.

## 4. Separation of Validation Tuning and Test Evaluation

- Missing-value medians and z-score standardization `(mean, std)` are fitted **exclusively on the Train split** and applied unchanged to Validation and Test.
- Class imbalance is mitigated via Train-only sample weighting (`inverse frequency` / `scale_pos_weight` / `Weighted BCE`).
- Model hyperparameters (regularization `C`, tree depth, learning rate) and classification thresholds (maximizing Validation `F1`) are selected **exclusively on the Validation split**.
- The **Test split** is evaluated exactly once per experiment run with zero tuning feedback.

## 5. Calibration Disclaimer

> **Model scores are uncalibrated ranking scores conditioned on the labeled KOI cohort (`CONFIRMED` vs `FALSE POSITIVE`, excluding `CANDIDATE`).**
> They **do not** represent calibrated Bayesian posterior probabilities that a candidate transit in the field is a genuine planet, because:
> 1. Survey vetting completeness, selection biases, and false-positive priors differ between the labeled KOI subset, excluded `CANDIDATE` targets, and blind transit surveys.
> 2. Class-weighted training (`scale_pos_weight`, balanced weights) shifts raw decision log-odds away from population base rates.
> 3. Reliability metrics (`Brier`, `ECE`) vary substantially across architectures and sample sizes.
