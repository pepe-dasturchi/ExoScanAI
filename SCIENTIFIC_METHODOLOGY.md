# EXO-SCAN Scientific Methodology & Astrophysical Formulations

This document provides a formal, paper-grade description of the scientific methodology, observational data provenance, photometric processing formulations, machine learning design, and cross-mission domain adaptation principles implemented in **EXO-SCAN**.

---

## 1. Astronomical Data Provenance & Archive Queries

EXO-SCAN acquires all data programmatically from official NASA archives via synchronous HTTPS Table Access Protocol (TAP) and Mikulski Archive for Space Telescopes (MAST) CAOM endpoints.

### 1.1 Kepler Objects of Interest (KOI) Cumulative Catalog
The primary training cohort is retrieved from the NASA Exoplanet Archive `cumulative` KOI table. To ensure reproducibility across archive refreshes, queries are ordered deterministically by canonical identifier:

```sql
SELECT kepid, kepoi_name, koi_disposition, ra, dec,
       koi_period, koi_time0bk, koi_duration, koi_depth,
       koi_model_snr, koi_impact, koi_ror, koi_dor,
       koi_steff, koi_slogg, koi_srad, koi_kepmag
FROM cumulative
WHERE koi_disposition IN ('CONFIRMED', 'FALSE POSITIVE')
ORDER BY kepoi_name ASC
```

### 1.2 Exclusion of Data Leakage & Vetting Indicators
Early exoplanet machine learning pipelines often suffered from severe data leakage by incorporating manual or automated vetting flags into training feature sets. EXO-SCAN explicitly excludes all downstream vetting observables:
- Excluded disposition flags: `koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec`.
- Excluded secondary metrics: `koi_score`, `koi_comment`, `koi_vet_date`.
- All features used in Track 2 are strictly derived from blind light-curve BLS extraction and independent stellar spectroscopy/astrometry.

### 1.3 Independent TESS Objects of Interest (TOI) Evaluation Catalog
To test cross-mission domain generalization on an independently surveyed population, EXO-SCAN queries the NASA Exoplanet Archive `toi` catalog:

```sql
SELECT tid, toi, tfopwg_disp, ra, dec,
       pl_orbper, pl_trandurh, pl_trandep,
       st_teff, st_logg, st_rad, st_tmag, st_dist, sectors
FROM toi
WHERE tfopwg_disp IN ('CP', 'KP', 'FP', 'FA')
ORDER BY toi ASC
```

#### Spatial Disjointness Filter
TESS observed portions of the original Kepler field during Sector 14, 15, 26, 40, and 53. To prevent target leakage into the cross-mission evaluation set, EXO-SCAN executes a spatial coordinate cross-match against all known Kepler targets:
$$|\alpha_{\text{TOI}} - \alpha_{\text{KOI}}| < 0.005^\circ \quad \land \quad |\delta_{\text{TOI}} - \delta_{\text{KOI}}| < 0.005^\circ$$
A total of **107 spatial overlaps** are identified and discarded, leaving **2,712 strictly independent TOIs** for cross-mission zero-shot benchmarking.

---

## 2. Supervised Labeling Policy & Star-Grouped Splitting

### 2.1 Binary Ground Truth Definitions
- **Kepler Supervised Labels**:
  - Positive ($y=1$): `CONFIRMED` ($N=2,746$). Validated exoplanets with verified planetary nature.
  - Negative ($y=0$): `FALSE POSITIVE` ($N=4,582$). Astrophysical false positives (eclipsing binaries, background blends) or instrumental artifacts.
  - Unvetted candidates (`CANDIDATE`, $N=2,284$) are **excluded** from training to avoid ambiguous or noisy label supervision.
- **TESS Ground Truth Labels**:
  - Positive ($y=1$): `CP` (Confirmed Planet, $N=813$) + `KP` (Known Planet, $N=499$).
  - Negative ($y=0$): `FP` (False Positive, $N=1,306$) + `FA` (False Alarm, $N=94$).
  - Unverified candidates (`PC`, `APC`) are excluded from benchmark scoring.

### 2.2 Star-Grouped Splitting (Zero-Leakage Guarantee)
Multiple exoplanets and transit candidates frequently orbit the same host star (multi-planet systems). In the Kepler catalog, 7,328 KOIs correspond to 6,424 unique host stars (`kepid`). 

If samples are partitioned randomly (I.I.D. split), transits from the same star appear simultaneously in train, validation, and test sets. Because stellar properties ($T_{\text{eff}}$, $\log g$, $R_*$, metallicity, photometric noise profile) are shared across candidates of the same star, an I.I.D. split allows models to memorize host stars rather than learning true transit physics.

EXO-SCAN implements a **stratified host-star grouped split** (`ml.data.splitting.stratified_group_split`):
1. Candidate groups are defined by unique stellar identifier: $G_i = \{c \in \text{KOIs} \mid \text{kepid}(c) = K_i\}$.
2. Groups are assigned to Train ($65\%$), Validation ($15\%$), or Test ($20\%$) using a greedy bin-packing algorithm that matches the target positive class ratio while enforcing:
   $$\mathcal{G}_{\text{train}} \cap \mathcal{G}_{\text{val}} = \emptyset, \quad \mathcal{G}_{\text{train}} \cap \mathcal{G}_{\text{test}} = \emptyset, \quad \mathcal{G}_{\text{val}} \cap \mathcal{G}_{\text{test}} = \emptyset$$
3. Resulting test partition contains **1,445 candidates across 1,285 unique stars** with exactly **0 star leakage**.

---

## 3. 9-Stage Photometric Preprocessing Pipeline

The preprocessing engine operates on calibrated Barycentric Corrected Julian Day (BKJD/BJD) time series and electron flux measurements (`PDCSAP_FLUX` preferred over `SAP_FLUX`):

$$\mathcal{D}_{\text{raw}} = \{(t_i, F_i, \sigma_i, Q_i)\}_{i=1}^N$$

### Stage 1: Quality Bitmask Masking
Measurements contaminated by spacecraft motion, momentum wheel desaturations, or radiation hits are filtered using mission bitmask standards:
- **Kepler**: Retains points where $(Q_i \ \& \ \text{0b0101001011111111}) = 0$.
- **TESS**: Retains points where $(Q_i \ \& \ \text{0b0111111111111111}) = 0$.

### Stage 2: Observation Gap Auditing
Observational data gaps $\Delta t_i = t_{i+1} - t_i > \Delta t_{\text{thresh}}$ (where $\Delta t_{\text{thresh}} = 3 \times \text{median}(\Delta t)$) partition the time series into independent continuous segments $\{S_k\}$. Detrending filters are evaluated independently within each segment to prevent edge-discontinuity artifacts.

### Stage 3: Baseline Normalization
Within each continuous segment $S_k$, baseline flux is normalized relative to the robust median:
$$f_i = \frac{F_i}{\text{median}(F_{j \in S_k})}$$

### Stage 4: Asymmetric Transit-Protecting Outlier Clipping
Stellar flares, cosmic ray remnants, and sudden pixel charge dumps produce positive flux spikes. Inverting standard symmetric sigma clipping, EXO-SCAN employs asymmetric thresholding:
$$\text{Reject } f_i \iff f_i > \text{median}(f) + \sigma_{\text{upper}} \cdot \text{MAD}(f) \quad \lor \quad f_i < \text{median}(f) - \sigma_{\text{lower}} \cdot \text{MAD}(f)$$
where $\sigma_{\text{upper}} = 4.5$ and $\sigma_{\text{lower}} = 8.0$. Deep planetary transits (typically $0.1\% - 2.0\%$ drops) are preserved, while positive instrumental artifacts are purged.

### Stage 5: Cadence-Aware Iterative Gap-Aware Detrending
Stellar rotation, starspots, and telescope thermal drift introduce low-frequency trends. EXO-SCAN applies an iterative Savitzky-Golay polynomial filter:
1. **Cadence Scaling**: The filter window width $W$ is parameterized in physical time ($T_{\text{window}} = 48\text{ hr}$) and converted dynamically based on the observed sampling cadence $\Delta t_{\text{median}}$:
   $$W_{\text{cadences}} = 2 \left\lfloor \frac{T_{\text{window}}}{2 \cdot \Delta t_{\text{median}}} \right\rfloor + 1$$
   - Kepler Long Cadence ($\Delta t \approx 29.4\text{ min}$): $W \approx 99$ cadences.
   - TESS Short Cadence ($\Delta t \approx 2.0\text{ min}$): $W \approx 1,441$ cadences.
2. **Iterative Inpainting**: Points falling within known or candidate transit windows are temporarily masked and linearly interpolated during polynomial fitting, ensuring that transit dips do not pull down the continuum baseline.
3. The detrended relative flux is:
   $$\tilde{f}_i = f_i - f_{\text{trend}}(t_i)$$

### Stage 6: Combined Differential Photometric Precision (CDPP 6.5hr)
CDPP quantifies the residual photometric noise on the timescale of a typical exoplanet transit:
$$\text{CDPP}_{6.5\text{hr}} = 10^6 \times \frac{\sigma_{\text{MAD}}\left( \text{running\_median}_{N_{6.5}}(\tilde{f}) \right)}{\sqrt{N_{6.5}}}$$
where $N_{6.5} = \lfloor 6.5\text{ hr} / \Delta t_{\text{median}} \rfloor$. The pipeline logs both raw and detrended CDPP to verify noise suppression.

### Stage 7: Box Least Squares (BLS) Transit Periodogram
For targets lacking pre-calculated ephemerides, the BLS algorithm fits an idealized periodic box-shaped transit model characterized by period $P$, duration $\tau$, and depth $\delta$:
$$h(t) = \begin{cases} -\delta & \text{if } \phi(t) \in [-\tau / 2P, +\tau / 2P] \\ 0 & \text{otherwise} \end{cases}$$
The periodogram evaluates the Signal Residue (SR) over a grid of trial periods $P \in [0.5, 30.0]\text{ days}$:
$$\text{SR}(P) = \sqrt{\frac{s^2}{r(1 - r)}}, \quad s = \sum_{i \in \text{in-transit}} \tilde{f}_i, \quad r = \frac{N_{\text{in-transit}}}{N_{\text{total}}}$$

### Stage 8: Phase Folding
Given optimal orbital period $P$ and reference epoch $T_0$, observation times are mapped into orbital phase coordinates:
$$\phi_i = \left( \frac{t_i - T_0}{P} \mod 1.0 \right) - 0.5, \quad \phi_i \in [-0.5, +0.5)$$

### Stage 9: Odd vs. Even Transit Depth Parity
To vet against eclipsing binary (EB) systems where primary and secondary eclipses mimic an exoplanet transit at half the true period, transits are partitioned into odd ($k = 1, 3, 5, \dots$) and even ($k = 0, 2, 4, \dots$) index sets:
$$\Delta \delta_{\text{odd/even}} = |\bar{\delta}_{\text{odd}} - \bar{\delta}_{\text{even}}|$$
A statistically significant $\Delta \delta > 2.5 \sigma_{\delta}$ serves as an indicator of an eclipsing binary.

---

## 4. 1D-CNN 3-Channel Representation & Sparse-Bin Interpolation

The deep learning classifier (`OneDCNNModel`) takes a standardized 3-channel $\mathbb{R}^{3 \times 64}$ phase-folded photometric representation:

```
Channel 0 (Global View):      Full orbital phase [-0.5, +0.5], 64 uniform bins.
Channel 1 (Local View):       Zoomed primary transit [-2.5 tau, +2.5 tau], 64 uniform bins.
Channel 2 (Odd-Even Diff):   [Local Odd - Local Even], 64 uniform bins.
```

### Remediation of Nyquist Ringing Artifacts in Channel 2
In sparse or single-quarter light curves, binning odd and even transits separately into 64 fine bins frequently leaves certain bins unpopulated ($N_{\text{odd}} = 0$ or $N_{\text{even}} = 0$). Naive division or subtraction in earlier systems produced artificial $\pm 1.0$ square-wave oscillations across the transit bottom.

EXO-SCAN remediates this artifact:
1. **Linear Interpolation**: Empty bins in the odd and even profiles are linearly interpolated from adjacent populated bins before differencing.
2. **Neutral Clamping**: If an entire sub-region lacks observations in both parities, the difference is strictly clamped to $0.0$.
3. **Single-Parity Attenuation**: If only one parity contains observations in a bin, the difference is attenuated by a factor of $0.35$ to prevent false positive binary flags:
   $$\text{Ch}_2[k] = \begin{cases} 
   \text{clamp}\left(\tilde{f}_{\text{odd}}[k] - \tilde{f}_{\text{even}}[k], [-2.5, 2.5]\right) & \text{both sampled} \\
   0.35 \cdot \text{clamp}\left(\tilde{f}_{\text{odd}}[k] - \text{baseline}, [-2.5, 2.5]\right) & \text{only odd sampled} \\
   0.0 & \text{neither sampled}
   \end{cases}$$

---

## 5. Machine Learning Formulation & Dual-Track Design

### 5.1 Track 1: Tabular Catalog Track (11 Features)
Trained on standard archival Kepler observables:
$$\mathbf{x}_{\text{cat}} = [P, \tau, \delta, \text{SNR}, b, R_p/R_*, a/R_*, \text{duty\_cycle}, T_{\text{eff}}, \log g, R_*, K_{\text{mag}}]$$
Provides historical benchmarking parity against legacy literature.

### 5.2 Track 2: BLS Photometric Track (9 Features)
Trained strictly on physical observables extractable from blind light curves:
$$\mathbf{x}_{\text{BLS}} = [P, \tau, \delta, R_p/R_*, a/R_*, \text{duty\_cycle}, T_{\text{eff}}, \log g, R_*]$$
Excludes Kepler-specific catalog vetting properties (`koi_model_snr`, `koi_impact`, `koi_kepmag`). Enables valid cross-mission transfer to TESS.

### 5.3 Platt Probability Recalibration
Raw model scores $s(\mathbf{x}) \in [0, 1]$ are empirical decision rankings, not calibrated probabilities. To assess calibration, EXO-SCAN fits a univariate logistic calibrator on the held-out validation set:
$$\hat{p}(y=1 \mid s) = \sigma(A \cdot s + B) = \frac{1}{1 + \exp(-(A \cdot s + B))}$$
Parameters $(A, B)$ are fitted using regularized maximum likelihood. On the test set, Platt scaling improves Expected Calibration Error (ECE):
- Logistic Regression: ECE $0.0793 \to 0.0638$
- Random Forest: ECE $0.0302 \to 0.0221$
- XGBoost: ECE $0.0249 \to 0.0195$

---

## 6. Cross-Mission Generalization to TESS

Evaluating Kepler-trained models on TESS represents an out-of-distribution domain adaptation challenge due to significant observational disparities:

| Systematic Dimension | Kepler Mission | TESS Mission | Astrophysical Impact |
| :--- | :--- | :--- | :--- |
| **Observation Baseline** | $\approx 4.0\text{ years}$ continuous | $\approx 27.4\text{ days}$ per sector | Long-period planets ($P > 15\text{d}$) exhibit only 1–2 transits in TESS. |
| **Photometric Cadence** | $29.4\text{ min}$ (long cadence) | $2.0\text{ min}$ (short cadence) | Fine transit ingress/egress resolution in TESS; requires cadence-scaled detrending. |
| **Optical Pixel Scale** | $3.98\text{ arcsec/pixel}$ | $21.0\text{ arcsec/pixel}$ | High blend and background eclipsing binary contamination in TESS apertures. |
| **Spectral Bandpass** | $420 - 900\text{ nm}$ (visible) | $600 - 1000\text{ nm}$ (red/NIR) | Limb darkening profiles and stellar variability amplitudes differ systematically. |

### Zero-Shot Transfer Findings ($N = 2,712$ TOIs)
- Evaluating the Catalog Track (11 features) on TESS resulted in severe performance degradation due to the absence of Kepler-specific `koi_model_snr` and `koi_kepmag`.
- Evaluating the **BLS Photometric Track (9 shared features)** maintained strong zero-shot discriminative ranking power:
  - **BLS XGBoost**: PR-AUC $= 0.7184$, ROC-AUC $= 0.7511$, F1 $= 0.7058$.
  - When restricting to Confirmed Planets (`CP` only vs. `FP`+`FA`), ROC-AUC reached **0.8046**.
- The 1D Convolutional Neural Network evaluated on real TESS 2-minute SPOC FITS curves achieved a zero-shot **PR-AUC of 0.7670** and **ROC-AUC of 0.7000**.
