# EXO-SCAN — Final Discrepancy Resolution Audit

**Audit Date**: 2026-12-11  
**Audit Scope**: Independent resolution of three scientific discrepancies flagged in prior reporting (`TOI-700` blind BLS period, CNN vs. BLS comparison fairness, and evaluation population generalization limits) without modifying ML model code, retraining weights, or altering existing benchmark metrics.  
**Reference Experiment**: `run_20261211T163019Z_s42` (Seed `42`, Config `exo-scan/ml/experiments/baseline_config.yaml`, aliased to `exo-scan/ml/experiments/runs/latest/`).

---

## Executive Summary & Classifications

| Issue | Audited Claim | Audit Classification | Core Finding |
| :--- | :--- | :---: | :--- |
| **1. TOI-700 BLS Period Discrepancy** | *"Period: 13.183676 days (matches confirmed multi-planet system TOI-700)"* (`INDEPENDENT_SCIENTIFIC_AUDIT.md`, L289) | **INCORRECT** | Confirmed TOI-700 planets (`b=9.977d`, `c=16.051d`, `e=27.810d`, `d=37.423d`) do **not** include `13.183676 d`. Only one `TOI-700 c` transit (`BTJD 1340.0907`) falls in Sector 1, and EXO-SCAN's single-sector ceiling (`span * 0.48 = 13.3826 d`) forces BLS to pair that single genuine transit with a noise dip at `BTJD 1326.9080`. Combining Sectors 1, 3, and 4 immediately recovers `TOI-700 c` at `16.0497 d` while power near `13.18 d` vanishes to noise. |
| **2. Fair CNN vs. BLS Model Comparison** | *"On the exact same 32 test curves, tabular BLS XGBoost achieves PR-AUC 0.9496"* (`INDEPENDENT_SCIENTIFIC_AUDIT.md`, L21) | **PARTIALLY VERIFIED / MISATTRIBUTED** | `PR-AUC = 0.9496` actually belongs to `xgboost_cohort` (trained cleanly on the 109 star-disjoint CNN training curves, NOT full-track `bls_xgboost`). Evaluating full-track `bls_xgboost` (4,785 training KOIs) on those 32 CNN test curves is **severely contaminated**: **21 of the 30 unique CNN test stars** (23 of 32 KOIs) reside in `tabular_track`'s Train/Validation partitions (`14` stars/`15` KOIs in Train, `7` stars/`8` KOIs in Val), inflating `bls_xgboost` to `PR-AUC = 1.0000`. |
| **3. Evaluation Population & Generalization** | Generalization of binary supervised evaluation (`7,328` KOIs) to blind exoplanet transit surveys | **VERIFIED WITH CRITICAL BOUNDARIES** | Live NASA TAP `cumulative` holds `9,564` KOIs (`2,748 CONFIRMED`, `4,839 FALSE POSITIVE`, `1,977 CANDIDATE` — correcting the prior report's `2,284` figure). Models exclude all `1,977` unvetted `CANDIDATE`s and evaluate on a `37.47%` positive binary split (`2,746` vs `4,582`), which differs sharply from blind photometric discovery base rates (`<1–5%`) and reflects vetted catalog selection effects. |

---

## Issue 1: TOI-700 (`TIC 150428135`) Blind BLS Period Discrepancy (`13.183676 d`)

### 1.1 Confirmed Ephemerides from NASA Exoplanet Archive

Querying live NASA Exoplanet Archive TAP (`pscomppars` and `toi`) on `2026-12-11` establishes four confirmed planets around `TOI-700` (`TIC 150428135`):

| Planet / TOI | Confirmed Period (`pscomppars`, d) | TOI Table Period (`toi`, d) | Transit Midpoint (`BTJD`) | Transit Depth (`ppm`) | Duration (`hr`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TOI-700 b** (`TOI 700.03`) | `9.97722` | `9.977273` | `1331.349645` | `459.9` | `2.258` |
| **TOI-700 c** (`TOI 700.01`) | `16.051104` | `16.051106` | `2303.157062` | `2768.5` | `1.397` |
| **TOI-700 e** (`TOI 700.04`) | `27.810124` | `27.809690` | `1352.999520` | `406.8` | `2.956` |
| **TOI-700 d** (`TOI 700.02`) | `37.423457` | `37.423684` | `1330.486155` | `737.6` | `3.365` |

- **Does `13.183676 d` match any confirmed TOI-700 planet?** **No.** The closest confirmed periods differ by `3.21 d` (`TOI-700 b`) and `2.87 d` (`TOI-700 c`).
- **Is `13.183676 d` an integer harmonic or sub-harmonic?** **No.** Exact half-periods and third-periods are `P_b / 2 = 4.9886 d`, `P_c / 2 = 8.0256 d`, `P_e / 2 = 13.9051 d`, and `P_d / 3 = 12.4746 d` — none match `13.1837 d`.

### 1.2 Root Cause Analysis in Original Sector 1 FITS (`tess2018206045859-s0001-0000000150428135-0120-s_lc.fits`)

Re-running EXO-SCAN's `PhotometricPreprocessor` (`Astropy BoxLeastSquares`) on the original MAST Sector 1 2-minute SPOC FITS file reproduces `13.183676 d` (`epoch_bjd = 1326.907995 BTJD`, `depth = 650.91 ppm`, `duration = 1.224 hr`, `SNR = 5.37`) and reveals three compounding mechanisms:

1. **Search-Ceiling Truncation Below `TOI-700 c` (`16.051 d`)**:  
   Sector 1 spans `27.8805 days` (`BTJD 1325.2955` to `1353.1760`, `20,076` FITS rows, `19,261` finite raw flux cadences -> `18,279` clean retained cadences; note the prior report's `2,752 -> 2,612` figure was factually inaccurate). In `exo-scan/backend/app/preprocessing/operations.py:713`, BLS hard-caps its search grid at `hi_p = min(max_period, span * 0.48) = 13.38263 d` across `480` linearly spaced periods `[0.40000, 13.38263] d`. Consequently, `TOI-700 c` (`16.0511 d`) lies **outside** the searchable period domain.
2. **Single-Transit Aliasing & Noise Pairing**:  
   Checking the confirmed ephemerides inside Sector 1 (`[1325.2955, 1353.1760]`):
   - Deepest planet **TOI-700 c (`2,768.5 ppm`)** produces **exactly one transit** in Sector 1 at `BTJD 1340.0907` (`min_flux = 0.99382`), immediately following the `1.135 d` Sector 1 data downlink gap (`1338.5205–1339.6552 BTJD`).
   - Shallow `~460–740 ppm` transits (`b`, `d`, `e`) fall near single-quarter 2-min white-noise scatter.
   - Constrained below `13.38263 d`, periodic BLS locks onto the single genuine `TOI-700 c` transit at `1340.0907 BTJD` and pairs it at separation `13.1837 d` with a minor random/continuum fluctuation at `1326.9080 BTJD` (`min_flux = 0.99648`, where **no** known TOI-700 transit occurs). Averaging the real `~2,769 ppm` dip with a noise floor yields the spurious `650.9 ppm` depth.
3. **Weak & Non-Distinctive Periodogram Peak**:  
   EXO-SCAN's Sector 1 spectrum shows near-flat power across competing noise/alias peaks (`13.193 d: 0.00009`, `7.718 d: 0.00008`, `8.233 d: 0.00008`, `8.721 d: 0.00008`, `12.000 d: 0.00008`, `9.073 d: 0.00008`, `12.678 d: 0.00008`).

### 1.3 Sensitivity to Detrending, Period Range & Multi-Sector Observations

Running high-resolution `astropy.timeseries.BoxLeastSquares.autopower` (`frequency_factor=5`) and varying detrending parameters on Sector 1 plus TESS **Sector 3** (`tess2018263035959-s0003-...-0123-s_lc.fits`, `20.28 d`) and **Sector 4** (`tess2018292075959-s0004-...-0124-s_lc.fits`, `25.37 d`) yields:

| Experiment Configuration | Retained Cadences | Recovered Period (`d`) | Measured Depth (`ppm`) | BLS Power / SNR | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Sector 1 default (`savgol`, 48h, `default` mask) | `18,279` | `13.183676` | `650.9` | `0.00009` / SNR `5.37` | Spurious pairing with `BTJD 1340.09` transit |
| Sector 1 (`savgol`, **24h** window) | `18,279` | **`7.723017`** | `482.1` | `0.00008` / SNR `3.56` | `13.18 d` disappears |
| Sector 1 (**`running_median`**, 48h) | `18,279` | **`12.836242`** | `703.8` | `0.00008` / SNR `7.75` | Period shifts by `-0.35 d` |
| Sector 1 (**`none`** detrending) | `18,279` | **`6.897904`** | `804.9` | `0.00009` / SNR `6.83` | `13.18 d` disappears |
| Sector 1 (`savgol`, 48h, `hard` / `hardest` mask) | `18,279` | `13.183676` | `650.9` | `0.00009` / SNR `5.37` | Identical (`0` quality-flagged cadences in S1 stream) |
| Sector 1 high-res autopower `[0.5, 22.0] d` (`savgol` 48h) | `18,279` | **`14.9–22.0 d` plateau** (`15.83 d` power `0.000108`) | `2238.5` | `0.000108` (`13.14 d`: `0.000079`) | Single-transit plateau dominates; `13.18 d` is sub-dominant |
| **Sector 3** default EXO-SCAN BLS | `12,378` | **`8.026754`** | `1831.3` | `0.00024` / SNR `12.71` | Exact sub-harmonic `P_c / 2` of `TOI-700 c` (`16.0511 / 2`) |
| **Sector 4** default EXO-SCAN BLS | `14,431` | **`11.068436`** | `472.8` | `0.00005` / SNR `4.17` | Low-SNR noise peak (`c` unrecovered in single sector) |
| **Combined Sectors 1 + 3 + 4** high-res BLS `[1.0, 42.0] d` | `45,088` | **`16.049677`** | **`2843.7`** | **`0.000352`** (`13.40 d`: `0.000060`) | **Clean recovery of `TOI-700 c`** (`2 P_c = 32.11 d` rank #2, `13.18 d` vanishes) |

### 1.4 Conclusion for Issue 1

The `13.183676 d` period is **not** a confirmed TOI-700 planet, **not** an orbital harmonic, and **not** a real periodic astrophysical signal. It is a **single-sector boundary/aliasing artifact** caused by truncating BLS at `span * 0.48 = 13.3826 d`, forcing the single `TOI-700 c` transit (`BTJD 1340.0907`) to align with a random residual fluctuation (`BTJD 1326.9080`). Claiming it *"matches confirmed multi-planet system TOI-700"* is factually **incorrect** and is corrected in `INDEPENDENT_SCIENTIFIC_AUDIT.md`.

---

## Issue 2: Fair 1D-CNN vs. BLS Tabular Model Comparison

### 2.1 Star & KOI Intersection Audit (`splits.json`)

Inspecting `exo-scan/ml/experiments/runs/latest/splits.json` compares the `30` unique stars (`32` KOIs) in `lightcurve_cnn_track.test` against all three partitions of `tabular_track` (`6,424` unique stars / `7,328` KOIs shared by `tabular_catalog_track` and `bls_photometric_track`):

| Partition Comparison vs. CNN Test (`30` unique stars / `32` KOIs) | Overlapping Unique Stars | Share of 30 CNN Test Stars | Overlapping KOIs |
| :--- | :---: | :---: | :---: |
| `tabular_track.train` (`4,175` stars / `4,785` KOIs) | **`14`** | `46.7%` | **`15`** |
| `tabular_track.val` (`964` stars / `1,098` KOIs) | **`7`** | `23.3%` | **`8`** |
| **Combined Train + Val Contamination** | **`21`** | **`70.0%`** | **`23`** |
| `tabular_track.test` (strictly held-out, `1,285` stars / `1,445` KOIs) | **`9`** | `30.0%` | **`9`** |

The `9` strictly disjoint CNN test stars (`4` positive, `5` negative) also held out from `tabular_track` are KICs `3446746, 4991208, 5342473, 5444392, 5473556, 6283224, 7663691, 9301506, 9896435`.

### 2.2 Disambiguation of `xgboost_cohort` vs. Full-Track `bls_xgboost`

Inspection of `evaluation_report.json` (`run_20261211T163019Z_s42`) resolves the naming confusion in `INDEPENDENT_SCIENTIFIC_AUDIT.md`:

| Model & Training Scope | Training Partition | Evaluated Partition | PR-AUC | ROC-AUC | F1 | Contamination Status on 32 CNN Test Curves |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`cnn_1d`** | `cnn_splits.train` (`109` KOIs / `98` stars) | `cnn_splits.test` (`32` curves / `30` stars) | `0.6766` | `0.6980` | `0.6667` | **Clean** (`0` star overlap) |
| **`logistic_regression_cohort`** (9 BLS feat.) | `cnn_splits.train` (`109` KOIs / `98` stars) | `cnn_splits.test` (`32` curves / `30` stars) | `0.9737` | `0.9647` | `0.8421` | **Clean** (`0` star overlap; fair apples-to-apples cohort baseline) |
| **`xgboost_cohort`** (9 BLS feat.) | `cnn_splits.train` (`109` KOIs / `98` stars) | `cnn_splits.test` (`32` curves / `30` stars) | **`0.9496`** | **`0.9412`** | **`0.8125`** | **Clean** (`0` star overlap; fair apples-to-apples cohort baseline) |
| **Full-track `bls_xgboost`** (9 BLS feat.) | `tabular_splits.train` (`4,785` KOIs / `4,175` stars) | `tabular_splits.test` (`1,445` KOIs / `1,285` stars) | `0.9362` | `0.9674` | `0.8730` | **Clean** (`0` star overlap within `tabular_splits`) |
| **Full-track `bls_xgboost`** *(invalid eval on 32 CNN test curves)* | `tabular_splits.train` (`4,785` KOIs) | `cnn_splits.test` (`32` curves) | `1.0000` *(inflated)* | `1.0000` *(inflated)* | `0.9714` *(inflated)* | **CONTAMINATED** (`21/30` test stars seen during train/val) |
| **Full-track `bls_xgboost`** *(on remaining 9 clean stars)* | `tabular_splits.train` (`4,785` KOIs) | Non-overlapping subset (`N = 9` stars: `4` pos / `5` neg) | `1.0000` *(underpowered)* | `1.0000` *(underpowered)* | — | **Underpowered (`N=9`)** |

### 2.3 Conclusion for Issue 2

- **Mislabeling Error**: Line 21 of `INDEPENDENT_SCIENTIFIC_AUDIT.md` inaccurately referred to `xgboost_cohort` (`PR-AUC = 0.9496`, trained on `N=109` KOIs) as *"tabular BLS XGBoost"* (which elsewhere denotes full-track `bls_xgboost` trained on `N=4,785` KOIs).
- **Contamination Verdict**: Any direct comparison of full-track `bls_xgboost` on the `32` CNN test curves is **contaminated (`70%` star overlap in Train/Val)** and must **not** be made. The valid apples-to-apples comparison on identical `N=109` train / `N=22` val / `N=32` test stars is `cnn_1d` (`PR-AUC = 0.6766`) vs. **`xgboost_cohort`** (`PR-AUC = 0.9496`) and **`logistic_regression_cohort`** (`PR-AUC = 0.9737`). Even under strict clean cohort matching, tabular physical features substantially outperform the 1D-CNN, though both `N=32` test metrics carry wide small-sample variance (`CNN 95% CI [0.5408, 0.9014]`).

---

## Issue 3: Evaluation Population & Generalization Limitations

### 3.1 Exact NASA Archive Disposition Breakdown

Querying live NASA Exoplanet Archive `cumulative` (`select koi_disposition, count(*) as n from cumulative group by koi_disposition`) on `2026-12-11` returns:

| `koi_disposition` | Total in `cumulative` | Share of `cumulative` (`N=9,564`) | Dropped (Non-Finite Ephemerides) | Included in Clean Supervised Dataset |
| :--- | :---: | :---: | :---: | :---: |
| **`CONFIRMED`** | `2,748` | `28.73%` | `2` | **`2,746`** (`y = 1`, `37.47%` of clean set) |
| **`FALSE POSITIVE`** | `4,839` | `50.60%` | `257` | **`4,582`** (`y = 0`, `62.53%` of clean set) |
| **`CANDIDATE`** | **`1,977`** | `20.67%` | *(Excluded by policy)* | **`0`** |
| **Total** | **`9,564`** | `100.00%` | `259` incomplete + `1,977` `CANDIDATE` | **`7,328`** (`6,424` unique stars) |

*(Note: Line 133 of `INDEPENDENT_SCIENTIFIC_AUDIT.md` previously cited `2,284` excluded `CANDIDATE`s; live NASA `cumulative` contains `1,977` `CANDIDATE`s as verified on `2026-12-11`.)*

### 3.2 Methodological Generalization Boundaries

1. **Exclusion of `1,977` Ambiguous/Unvetted `CANDIDATE`s**: Supervised training and test benchmarks evaluate solely on resolved KOIs (`CONFIRMED` vs `FALSE POSITIVE`). Ambiguous signals lacking conclusive spectroscopic or follow-up vetting are never scored in the benchmark, meaning test PR-AUC (`0.9362`) reflects separation between historically resolved classes rather than borderline unresolved discoveries.
2. **Confirmation & Follow-Up Selection Bias**: `CONFIRMED` KOIs over-represent brighter stars, higher-SNR transits, multi-planet systems (statistical multiplicity validation), and targets prioritized by RV/AO follow-up campaigns—while fainter or single-transit candidates often remain `CANDIDATE` or fail confirmation.
3. **Class Prevalence Mismatch (`37.47%` vs. Real Surveys)**: The clean KOI evaluation split has `37.47%` positives (`36.68%` in Test). In an untargeted blind transit search across raw stellar light curves (or unvetted TESS Sectors), true transiting planets represent a tiny minority (`~0.5%–5%` depending on stellar sample and threshold). Because Precision and PR-AUC shift sharply under extreme class imbalance (`PPV = TP / (TP + FP)` drops as negatives outnumber positives `20:1–100:1`), test Precision (`0.8195`) and calibrated probabilities do **not** transfer directly as physical discovery probabilities (`is_calibrated_probability: false`).
4. **Domain Shift Across Missions (`Kepler` $\to$ `TESS`)**: Zero-shot evaluation on `2,712` non-Kepler TOIs confirms real degradation (`BLS XGBoost` `PR-AUC: 0.9362 -> 0.7184`, `ECE: 0.0279 -> 0.1518`) driven by shorter `~27 d` TESS sectors, larger `21"/pixel` PSF blending, brighter target populations, and single-transit `KP` contamination.
