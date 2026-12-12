# EXO-SCAN Scientific Reproducibility Audit & Execution Protocol

This document provides the audited environment specifications, deterministic reproduction protocols, verified dataset checksums, and random seed stability analyses for **EXO-SCAN**.

---

## 1. Verified Runtime Environment

The canonical reference experiment (`run_20261210T185652Z_s42`) was executed and audited under the following verified environment:

| Component | Verified Specification | Execution Context |
| :--- | :--- | :--- |
| **Python** | `3.11.2` (64-bit) | Container virtual environment (`exo-scan/.venv`) |
| **Platform** | `Linux-4.19.0-gvisor-x86_64-with-glibc2.36` | Containerized x86_64 sandbox |
| **NumPy** | `2.4.6` | SIMD-vectorized array operations |
| **SciPy** | `1.17.1` | Optimization, Savitzky-Golay filtering, statistical distributions |
| **Scikit-Learn** | `1.9.1` | Logistic Regression, Random Forest, metrics |
| **XGBoost** | `2.1.4` | C++ Booster runtime with `.ubj` universal binary serialization |
| **PyTorch** | `2.15.0+cpu` | Conv1D model training and forward-pass inference |
| **Astropy** | `7.2.4` | FITS BINTABLE parsing and BLS periodogram computation |
| **FastAPI** | `0.115.6` | Scientific API service |
| **Uvicorn** | `0.34.0` | ASGI server |
| **Node.js** | `v20.18.0` | Supervisor server and full-stack HTTP tests |

All Python dependencies are pinned in [`exo-scan/requirements-lock.txt`](./exo-scan/requirements-lock.txt) and [`exo-scan/backend/pyproject.toml`](./exo-scan/backend/pyproject.toml).

---

## 2. Dataset Cryptographic Checksums (SHA-256)

All dataset partitions and cohorts are frozen with SHA-256 cryptographic hashes in `dataset_manifest.json`:

| Dataset Description | Relative Path | SHA-256 Checksum | Record Count |
| :--- | :--- | :--- | :---: |
| **Kepler KOI Cumulative Catalog** | `exo-scan/data/ml/koi_catalog_cohort.json` | `31042d17e59d8cd9a130aa4e57a913a480216dec6b189e4d620a3ff427379e1d` | 7,328 records (2,746 pos / 4,582 neg; 6,424 stars) |
| **Kepler Light-Curve CNN Cohort** | `exo-scan/data/ml/kepler_lc_cnn_cohort.json` | `ad717fa561dcec1c073551da49501d5f3bd835619f14dbe06e376166584cb366` | 163 examples (88 pos / 75 neg; 150 stars) |
| **TESS TOI Cross-Mission Catalog** | `exo-scan/data/ml/tess_toi_catalog.json` | `e2d5530a20f8e3bb68606facfe63412fb79ef425202a8b0d82e8b6c079096d66` | 2,712 clean TOIs (107 Kepler overlaps excluded) |
| **TESS SPOC FITS Evaluation Cohort** | `exo-scan/data/ml/tess_lc_cnn_cohort.json` | `52ef59e4472380e3200a209c6739e586ca85d2b8f77a7deee73095d5b310df6a` | 22 TESS SPOC 2-min FITS curves (12 pos / 10 neg) |

---

## 3. Trained Model Artifact Cryptographic Checksums

The trained artifacts stored under `exo-scan/ml/models/artifacts/latest/` match the following verified SHA-256 checksums:

| Artifact File | Checksum (SHA-256) | Byte Size | Description |
| :--- | :--- | :---: | :--- |
| `xgboost.ubj` | `09f6e21077b4b455d02e3828ed370b5550b8cf0dfae929b7ad8c61b75f7d26f6` | 137,364 | Track 1 XGBoost C++ Booster |
| `xgboost.json` | `fd49ce49ad5e555d580d836711b521d845e713af921c7f11f210b137b81bd1c6` | 239,944 | Track 1 XGBoost JSON metadata & trees |
| `random_forest.json` | `bfccc068356a70793b82ca93a086c80f941ad1f7482cdf337ba4d5249ed925e5` | 1,326,981 | Track 1 Random Forest (200 trees) |
| `logistic_regression.json`| `fc2d063367b7f38ca707406a7c291fb38ec75bc26984164328037271b49d9286` | 1,481 | Track 1 Logistic Regression |
| `tabular_transformer.json` | `a26a6a4e4b83feb494078fee911f89fba50a5cd7d05aa6d8f60fa9650d97585b` | 3,111 | Track 1 Feature Medians & Scaler |
| `platt_calibrators.json` | `ca62106eb6dc345e8a36112a4b28d57bda520c4b99cc450fc3c9291890f9178a` | 448 | Track 1 Platt Calibrators |
| `bls_xgboost.ubj` | `fa240f2df62db6ebcbf3618594fe6786b49d850ae070b07299e9944def13b87b` | 136,548 | Track 2 BLS XGBoost C++ Booster |
| `bls_xgboost.json` | `67809b7e60ea030a45cd2c6d1dd7632fc0da36a955d0fd2784d8a2535039c0a7` | 237,764 | Track 2 BLS XGBoost JSON |
| `bls_random_forest.json` | `443191b2c4ebe2dec2654c933f12e49c804ea797b2b41e2720eb9f523d2ce537` | 1,324,534 | Track 2 BLS Random Forest (200 trees) |
| `bls_logistic_regression.json` | `1ed3bad466bc0b8bf768492f0a79ac7c812d1a982049a1aa5d5eda21abd2597b` | 1,289 | Track 2 BLS Logistic Regression |
| `bls_transformer.json` | `50e05505a44a47068af587ec5dfe9ea9377cb616926238497644c3d215a67ebe` | 2,741 | Track 2 BLS Feature Medians & Scaler |
| `bls_platt_calibrators.json`| `6eb0de03d54753666967ee543cd8e705e07b2e86876eec42034c9afc2ddcbb2c` | 451 | Track 2 BLS Platt Calibrators |
| `cnn_1d.pt` | `0b04cc0cfec843acf963990c0123ea2ac2aace36cacf38d5fa3d3df2b6ab81dc` | 31,343 | PyTorch 1D-CNN State Dict |
| `cnn_1d.json` | `971dcd2e94ceb810991cd82893906508f3e41cd01722ce6d90dc7975706fca42` | 28,941 | 1D-CNN Architecture & Weights JSON |

---

## 4. Save/Load Parity Verification

To prove that serializing models to disk does not corrupt prediction outputs, EXO-SCAN compares scores predicted by newly trained in-memory instances against reloaded instances:

$$\Delta_{\text{max}} = \max_{i} |s_{\text{trained}}(\mathbf{x}_i) - s_{\text{reloaded}}(\mathbf{x}_i)|$$

| Model Architecture | Serialization Format | Reloaded Framework | Maximum Absolute Difference ($\Delta_{\text{max}}$) | Parity Status |
| :--- | :--- | :--- | :---: | :---: |
| `logistic_regression` | `.joblib` / `.json` | Scikit-Learn & Pure Python | `0.0` | **Bit-Exact Identical** |
| `random_forest` | `.joblib` / `.json` | Scikit-Learn & Pure Python | $2.22 \times 10^{-16}$ | **Floating-Point Precision Limit** |
| `xgboost` | `.ubj` / `.json` | XGBoost C++ Booster | `0.0` | **Bit-Exact Identical** |
| `bls_logistic_regression` | `.joblib` / `.json` | Scikit-Learn & Pure Python | `0.0` | **Bit-Exact Identical** |
| `bls_random_forest` | `.joblib` / `.json` | Scikit-Learn & Pure Python | $2.22 \times 10^{-16}$ | **Floating-Point Precision Limit** |
| `bls_xgboost` | `.ubj` / `.json` | XGBoost C++ Booster | `0.0` | **Bit-Exact Identical** |
| `cnn_1d` | `.pt` / `.json` | PyTorch & Pure Python | `0.0` | **Bit-Exact Identical** |

---

## 5. Seed-42 Reproduction Verification Protocol

A fresh reproduction run (`repro_check_s42`) was executed from scratch to test reproducibility against the reference run (`run_20261210T185652Z_s42`).

### Command Executed:
```bash
SEED=42 RUN_ID=repro_check_s42 bash exo-scan/scripts/train_ml.sh --no-update-latest
```

### Automated Comparison Assertions:
```python
import json, pathlib

ref = json.loads(pathlib.Path("exo-scan/ml/experiments/runs/run_20261210T185652Z_s42/evaluation_report.json").read_text())
repro = json.loads(pathlib.Path("exo-scan/ml/experiments/runs/repro_check_s42/evaluation_report.json").read_text())

assert ref["dataset_manifest"] == repro["dataset_manifest"]
assert ref["tabular_catalog_track"] == repro["tabular_catalog_track"]
assert ref["bls_photometric_track"] == repro["bls_photometric_track"]
assert ref["lightcurve_cnn_track"] == repro["lightcurve_cnn_track"]
assert ref["cross_mission_tess_track"] == repro["cross_mission_tess_track"]
```

**Result: 100% BIT-FOR-BIT MATCH.**
All dataset manifests, split counts, positive/negative partitions, selected hyperparameters, validation metrics, test PR-curves, confusion matrices, Platt recalibrators, bootstrap 95% confidence intervals, and cross-mission TESS evaluations reproduced identically.

---

## 6. Full Verification Command Suite

All automated tests can be verified independently via the provided scripts:

```bash
# 1. Run unit test suite (26 offline mocked tests)
bash exo-scan/scripts/test.sh

# 2. Run live NASA archive integration tests (Kepler-10 + TIC 150428135 / TESS)
RUN_INTEGRATION_TESTS=1 bash exo-scan/scripts/test.sh

# 3. Run full-stack HTTP end-to-end integration test
RUN_E2E_TESTS=1 bash exo-scan/scripts/test.sh

# 4. Run codebase static analysis & linting
exo-scan/.venv/bin/ruff check --config exo-scan/backend/pyproject.toml exo-scan/backend exo-scan/ml exo-scan/tests

# 5. Run frontend compilation and type-check
npm run build
npm run lint
```
