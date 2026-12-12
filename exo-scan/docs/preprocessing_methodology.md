# Photometric Preprocessing Pipeline & Transit Preservation

EXO-SCAN transforms raw NASA Kepler and TESS FITS light curves into clean, reproducible, scientifically usable time series while keeping `data/raw/` strictly read-only and writing processed outputs to `data/processed/`.

## 9-Stage Pipeline Overview

1. **Missing-Value Handling**: Audits `TIME`, `PDCSAP_FLUX` / `SAP_FLUX`, and flux uncertainties, classifying `NaN`, non-finite, and non-positive cadences explicitly without silent deletion.
2. **Invalid Observation Filtering**: Decodes Kepler 32-bit `QUALITY` bitmasks (`default`, `hard`, `hardest`, or `none`) and duplicate/non-monotonic timestamps, logging a per-flag histogram.
3. **Flux Normalization**: Scales flux and uncertainties to relative baseline (`1.0` median/mean) or parts-per-million (`ppm`).
4. **Transit-Aware Outlier Detection**: Uses asymmetric MAD sigma-clipping (`sigma_upper = 4.5`, `sigma_lower = 8.0`) with `protect_coherent_dips = true` so multi-cadence planetary transits are never clipped as single-point outliers.
5. **Gap-Aware Iterative Detrending**: Splits the time series across downlink/sector gaps (`gap_threshold_days = 0.5 d`), applies Savitzky-Golay (`scipy.signal.savgol_filter` / pure-Python polynomial least-squares) or running-median smoothing with iterative transit-masking (`detrend_iterations = 3`).
6. **Noise & Quality Analysis**: Measures raw vs. processed RMS, MAD, 6.5-hour CDPP (`ppm`), retention percentage, and gap counts.
7. **Before-and-After Visualization**: Exposes aligned raw, masked, trend-model, detrended, and phase-folded arrays for interactive inspection.
8. **Phase Folding**: Folds timestamps onto `[-0.5, 0.5)` orbital phase with robust phase-binned medians and standard errors.
9. **Transit Signal Inspection**: Evaluates Box Least Squares (BLS) or known-period transit depth, SNR, in/out-of-transit cadence counts, secondary eclipse depth, and odd-vs-even transit depth consistency.

## How Detrending Can Accidentally Remove Genuine Planetary Signals

Detrending separates slow stellar variability (starspot modulation, rotational trends) from brief planetary transits. Done carelessly, it can destroy real signals or create false ones:

- **Window Too Narrow (`W < 3 × T_dur`)**: If a Savitzky-Golay or median window is comparable to the transit duration (e.g., a 12-hour window on a 6-hour transit), the continuum polynomial bends downward *into* the transit trough, attenuating transit depth or erasing shallow Earth-sized transits entirely. EXO-SCAN emits explicit warnings whenever `window_days < 0.5 d` or `< 3 × transit_duration`.
- **Unmasked Continuum Fitting (Transit "Ringing")**: Fitting a polynomial across an unmasked transit pulls the baseline down during the transit and pushes it upward just before ingress and after egress, creating artificial bright "shoulders" around the dip. EXO-SCAN performs iterative sigma-clipped masking (`detrend_mask_sigma = 2.5`) so in-transit cadences are interpolated over during trend estimation.
- **Boundary Ringing Across Telemetry Gaps**: Filtering across Kepler's 1–3 day monthly downlink gaps causes sharp step jumps to ring into adjacent cadences, mimicking transit dips. EXO-SCAN splits segments at `gap_threshold_days` before smoothing.
- **Symmetric Outlier Clipping**: Aggressive lower-tail clipping (`-3σ`) treats deep hot-Jupiter or eccentric transits as downward outliers. EXO-SCAN uses asymmetric bounds and protects consecutive coherent negative cadences.

## Reproducibility & Raw/Processed Separation

- Original `.fits` files in `exo-scan/data/raw/` are never modified.
- Processed time series (`*.processed.json`) and audit manifests (`*.manifest.json`) are saved under `exo-scan/data/processed/<mission>/<target>/`, keyed by a deterministic 16-char `config_hash` and `raw_source_sha256` alongside the exact CLI command to reproduce the run.
