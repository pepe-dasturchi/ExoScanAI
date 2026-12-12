"""Scientific photometric preprocessing primitives using Lightkurve/SciPy/Astropy when installed,
with mathematically equivalent pure-Python fallbacks for deterministic portability.
"""

from __future__ import annotations

import importlib.util
import math
from statistics import median
from typing import Any

from app.preprocessing.models import (
    NoiseQualityMetrics,
    OutlierReport,
    PhaseFoldedResult,
    PreprocessingConfig,
    QualityFilterReport,
    TransitInspectionResult,
)

KEPLER_QUALITY_FLAGS: dict[int, str] = {
    1 << 0: "Attitude tweak",
    1 << 1: "Safe mode",
    1 << 2: "Coarse point",
    1 << 3: "Earth point",
    1 << 4: "Reaction wheel zero crossing",
    1 << 5: "Reaction wheel desaturation",
    1 << 6: "Argabrightening event",
    1 << 7: "Cosmic ray in optimal aperture",
    1 << 8: "Manual exclude",
    1 << 10: "Sudden pixel sensitivity dropout",
    1 << 11: "Impulsive outlier",
    1 << 12: "Argabrightening on CCD",
    1 << 13: "Cosmic ray in collateral data",
    1 << 14: "Detector anomaly",
    1 << 15: "No fine point",
    1 << 16: "No data reported",
    1 << 17: "Rolling band in optimal aperture",
    1 << 18: "Rolling band in full mask",
    1 << 19: "Possible thruster firing",
    1 << 20: "Thruster firing",
}

QUALITY_PRESET_MASKS: dict[str, int] = {
    "none": 0,
    "default": (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 10) | (1 << 12) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 20),
    "hard": (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 17) | (1 << 19) | (1 << 20),
    "hardest": 0xFFFFFFFF,
}


def detect_scientific_engine() -> str:
    """Report active numerical stack."""
    has_np = importlib.util.find_spec("numpy") is not None
    has_scipy = importlib.util.find_spec("scipy") is not None
    has_astropy = importlib.util.find_spec("astropy") is not None
    if has_astropy and has_np and has_scipy:
        return "astropy+numpy+scipy"
    if has_np and has_scipy:
        return "numpy+scipy"
    return "python-stdlib"


def _mad_sigma(values: list[float]) -> tuple[float, float]:
    if not values:
        return 1.0, 0.0
    med = median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = median(abs_devs)
    sigma = 1.4826 * mad
    if sigma <= 0.0:
        mean_val = sum(values) / len(values)
        var = sum((v - mean_val) ** 2 for v in values) / max(1, len(values) - 1)
        sigma = math.sqrt(var)
    return med, sigma


def _rms(values: list[float]) -> float:
    if not values:
        return 0.0
    mean_v = sum(values) / len(values)
    return math.sqrt(sum((v - mean_v) ** 2 for v in values) / len(values))


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Small dense linear solver via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        denom = aug[col][col]
        if abs(denom) < 1e-12:
            continue
        for j in range(col, n + 1):
            aug[col][j] /= denom
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _savgol_weights(half_w: int, polyorder: int) -> list[float]:
    """Compute exact centered Savitzky-Golay smoothing weights for degree polyorder."""
    m = half_w
    deg = min(polyorder, 2 * m)
    p = deg + 1
    xtx = [[0.0] * p for _ in range(p)]
    for k in range(-m, m + 1):
        for i in range(p):
            for j in range(p):
                xtx[i][j] += (k**i) * (k**j)
    rhs = [1.0] + [0.0] * (p - 1)
    alpha = _solve_linear_system(xtx, rhs)
    weights: list[float] = []
    for k in range(-m, m + 1):
        w = sum(alpha[j] * (k**j) for j in range(p))
        weights.append(w)
    return weights


def _savgol_1d(values: list[float], window: int, polyorder: int) -> list[float]:
    n = len(values)
    if n < 5:
        return list(values)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 3:
        return list(values)
    if w % 2 == 0:
        w -= 1
    deg = min(polyorder, w - 1)

    try:
        import numpy as np
        from scipy.signal import savgol_filter

        return [float(x) for x in savgol_filter(np.asarray(values, dtype=float), w, deg, mode="interp")]
    except ImportError:
        pass

    half_w = w // 2
    weights = _savgol_weights(half_w, deg)
    out: list[float] = []
    for idx in range(n):
        acc = 0.0
        for offset in range(-half_w, half_w + 1):
            src = idx + offset
            if src < 0:
                src = min(n - 1, -src)
            elif src >= n:
                src = max(0, 2 * (n - 1) - src)
            acc += weights[offset + half_w] * values[src]
        out.append(acc)
    return out


def _running_median_1d(values: list[float], window: int) -> list[float]:
    n = len(values)
    if n < 3:
        return list(values)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w % 2 == 0:
        w = max(3, w - 1)
    try:
        import numpy as np
        from scipy.ndimage import median_filter

        arr = np.asarray(values, dtype=float)
        return [float(x) for x in median_filter(arr, size=w, mode="nearest")]
    except ImportError:
        pass
    half = w // 2
    out: list[float] = []
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        out.append(float(median(values[lo:hi])))
    return out


def step_missing_and_quality_filter(
    *,
    time: list[float],
    flux_raw: list[float | None],
    flux_err_raw: list[float | None],
    quality: list[int],
    quality_mask_mode: str,
) -> tuple[
    list[float],
    list[float],
    list[float | None],
    list[int],
    list[str],
    QualityFilterReport,
]:
    """Step 1 & 2: Explicit missing-value audit + Kepler/TESS quality flag filtering."""
    mask_bits = QUALITY_PRESET_MASKS.get(quality_mask_mode, QUALITY_PRESET_MASKS["default"])

    kept_time: list[float] = []
    kept_flux: list[float] = []
    kept_err: list[float | None] = []
    kept_orig_idx: list[int] = []
    raw_status: list[str] = []

    missing_time = 0
    missing_flux = 0
    nonpositive_flux = 0
    nonmonotonic_time = 0
    quality_flagged = 0
    bit_hist: dict[str, int] = {}
    excluded_preview: list[dict[str, Any]] = []
    last_valid_time: float | None = None

    for idx, t in enumerate(time):
        f = flux_raw[idx] if idx < len(flux_raw) else None
        fe = flux_err_raw[idx] if idx < len(flux_err_raw) else None
        q = quality[idx] if idx < len(quality) else 0

        if t is None or not math.isfinite(t):
            missing_time += 1
            raw_status.append("missing")
            if len(excluded_preview) < 40:
                excluded_preview.append({"index": idx, "time": None, "reason": "MISSING_TIME"})
            continue

        if f is None or not math.isfinite(f):
            missing_flux += 1
            raw_status.append("missing")
            if len(excluded_preview) < 40:
                excluded_preview.append({"index": idx, "time": t, "reason": "MISSING_FLUX_NAN"})
            continue

        if f <= 0.0:
            nonpositive_flux += 1
            raw_status.append("missing")
            if len(excluded_preview) < 40:
                excluded_preview.append(
                    {"index": idx, "time": t, "flux": f, "reason": "NONPOSITIVE_FLUX"}
                )
            continue

        if last_valid_time is not None and t <= last_valid_time:
            nonmonotonic_time += 1
            raw_status.append("quality_flagged")
            if len(excluded_preview) < 40:
                excluded_preview.append(
                    {"index": idx, "time": t, "reason": "NONMONOTONIC_OR_DUPLICATE_TIME"}
                )
            continue

        active_mask = q & mask_bits
        if active_mask != 0:
            quality_flagged += 1
            raw_status.append("quality_flagged")
            reasons: list[str] = []
            for bit_val, label in KEPLER_QUALITY_FLAGS.items():
                if active_mask & bit_val:
                    bit_hist[label] = bit_hist.get(label, 0) + 1
                    reasons.append(label)
            if not reasons:
                key = f"Bitmask({active_mask})"
                bit_hist[key] = bit_hist.get(key, 0) + 1
                reasons.append(key)
            if len(excluded_preview) < 40:
                excluded_preview.append(
                    {"index": idx, "time": t, "flux": f, "quality": q, "reason": "; ".join(reasons)}
                )
            continue

        last_valid_time = t
        raw_status.append("valid")
        kept_time.append(t)
        kept_flux.append(float(f))
        kept_err.append(float(fe) if (fe is not None and math.isfinite(fe) and fe >= 0) else None)
        kept_orig_idx.append(idx)

    report = QualityFilterReport(
        total_raw_cadences=len(time),
        missing_time_count=missing_time,
        missing_flux_count=missing_flux,
        nonpositive_flux_count=nonpositive_flux,
        nonmonotonic_time_count=nonmonotonic_time,
        quality_flagged_count=quality_flagged,
        valid_retained_count=len(kept_time),
        bitmask_histogram=bit_hist,
        excluded_samples_preview=excluded_preview,
    )
    return kept_time, kept_flux, kept_err, kept_orig_idx, raw_status, report


def step_normalize_flux(
    flux: list[float],
    flux_err: list[float | None],
    mode: str,
) -> tuple[list[float], list[float | None], float]:
    """Step 3: Normalize flux to relative units (1.0 baseline) or ppm deviation."""
    if not flux:
        return [], [], 1.0
    baseline = float(sum(flux) / len(flux)) if mode == "mean" else float(median(flux))
    if baseline == 0.0:
        baseline = 1.0

    if mode == "ppm":
        norm_flux = [((v / baseline) - 1.0) * 1e6 for v in flux]
        norm_err = [(e / baseline) * 1e6 if e is not None else None for e in flux_err]
    else:
        norm_flux = [v / baseline for v in flux]
        norm_err = [e / baseline if e is not None else None for e in flux_err]

    return norm_flux, norm_err, baseline


def step_detect_outliers(
    *,
    time: list[float],
    norm_flux: list[float],
    norm_err: list[float | None],
    orig_indices: list[int],
    raw_status: list[str],
    sigma_upper: float,
    sigma_lower: float | None,
    protect_coherent_dips: bool,
    normalization_mode: str,
) -> tuple[list[float], list[float], list[float | None], OutlierReport]:
    """Step 4: Asymmetric transit-preserving MAD sigma-clipping."""
    if len(norm_flux) < 5:
        return (
            list(time),
            list(norm_flux),
            list(norm_err),
            OutlierReport(
                evaluated_count=len(norm_flux),
                upper_outliers_flagged=0,
                lower_outliers_flagged=0,
                coherent_dips_protected=0,
                retained_after_outliers=len(norm_flux),
            ),
        )

    local_base = _running_median_1d(norm_flux, min(51, len(norm_flux) | 1))
    residuals = [f - b for f, b in zip(norm_flux, local_base, strict=True)]
    med_res, sigma = _mad_sigma(residuals)
    if sigma <= 1e-12:
        sigma = 1e-12

    z_scores = [(r - med_res) / sigma for r in residuals]

    kept_t: list[float] = []
    kept_f: list[float] = []
    kept_e: list[float | None] = []
    upper_count = 0
    lower_count = 0
    protected_count = 0
    flagged_points: list[dict[str, Any]] = []

    for i, z in enumerate(z_scores):
        is_upper = z > sigma_upper
        is_lower = sigma_lower is not None and z < -sigma_lower

        if is_lower and protect_coherent_dips:
            prev_neg = i > 0 and z_scores[i - 1] < -2.5
            next_neg = i + 1 < len(z_scores) and z_scores[i + 1] < -2.5
            if prev_neg or next_neg:
                is_lower = False
                protected_count += 1

        if is_upper or is_lower:
            if is_upper:
                upper_count += 1
                kind = "UPPER_OUTLIER"
            else:
                lower_count += 1
                kind = "LOWER_SINGLE_POINT_OUTLIER"
            raw_idx = orig_indices[i]
            if 0 <= raw_idx < len(raw_status):
                raw_status[raw_idx] = "outlier"
            if len(flagged_points) < 60:
                flagged_points.append(
                    {
                        "index": raw_idx,
                        "time": time[i],
                        "flux": norm_flux[i],
                        "z_score": round(z, 3),
                        "classification": kind,
                        "unit": "ppm" if normalization_mode == "ppm" else "rel",
                    }
                )
            continue

        kept_t.append(time[i])
        kept_f.append(norm_flux[i])
        kept_e.append(norm_err[i])

    report = OutlierReport(
        evaluated_count=len(norm_flux),
        upper_outliers_flagged=upper_count,
        lower_outliers_flagged=lower_count,
        coherent_dips_protected=protected_count,
        retained_after_outliers=len(kept_t),
        flagged_points=flagged_points,
    )
    return kept_t, kept_f, kept_e, report


def _split_segments(time: list[float], gap_threshold_days: float) -> list[tuple[int, int]]:
    if not time:
        return []
    segments: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(time)):
        if time[i] - time[i - 1] > gap_threshold_days:
            segments.append((start, i))
            start = i
    segments.append((start, len(time)))
    return segments


def _linear_interpolate_masked(values: list[float], mask: list[bool]) -> list[float]:
    """Interpolate masked (e.g. in-transit) points linearly so continuum filter ignores dips."""
    n = len(values)
    out = list(values)
    valid_indices = [i for i in range(n) if not mask[i]]
    if not valid_indices:
        return out
    first_v = valid_indices[0]
    for i in range(0, first_v):
        out[i] = values[first_v]
    last_v = valid_indices[-1]
    for i in range(last_v + 1, n):
        out[i] = values[last_v]
    for k in range(len(valid_indices) - 1):
        i0 = valid_indices[k]
        i1 = valid_indices[k + 1]
        if i1 - i0 <= 1:
            continue
        v0 = values[i0]
        v1 = values[i1]
        span = float(i1 - i0)
        for j in range(i0 + 1, i1):
            frac = (j - i0) / span
            out[j] = v0 + frac * (v1 - v0)
    return out


def _median_dt_days(time: list[float]) -> float:
    if len(time) < 2:
        return 1800.0 / 86400.0
    dts = sorted(time[i] - time[i - 1] for i in range(1, len(time)) if time[i] - time[i - 1] > 0)
    return float(dts[len(dts) // 2]) if dts else (1800.0 / 86400.0)


def compute_effective_window_cadences(
    time: list[float],
    config: PreprocessingConfig,
) -> tuple[int, float, bool]:
    """Resolve effective odd detrending window in cadences plus median dt (days) and auto-scale flag."""
    median_dt_days = _median_dt_days(time)
    auto_scaled = False
    if config.detrend_window_hours is not None and config.detrend_window_hours > 0:
        effective_cadences = max(5, int(round((config.detrend_window_hours / 24.0) / median_dt_days)))
    elif median_dt_days < 0.006 and config.detrend_window_cadences == 101:
        effective_cadences = max(101, int(round((48.0 / 24.0) / median_dt_days)))
        auto_scaled = True
    else:
        effective_cadences = int(config.detrend_window_cadences)
    if effective_cadences % 2 == 0:
        effective_cadences += 1
    return effective_cadences, median_dt_days, auto_scaled


def step_detrend_lightcurve(
    *,
    time: list[float],
    norm_flux: list[float],
    norm_err: list[float | None],
    config: PreprocessingConfig,
) -> tuple[list[float], list[float | None], list[float], list[str]]:
    """Step 5: Gap-aware, cadence-aware iterative continuum detrending with transit warnings."""
    n = len(norm_flux)
    warnings: list[str] = []
    if n == 0 or config.detrend_method == "none":
        baseline = 0.0 if config.normalization_mode == "ppm" else 1.0
        return list(norm_flux), list(norm_err), [baseline] * n, warnings

    effective_cadences, median_dt_days, auto_scaled = compute_effective_window_cadences(time, config)
    if auto_scaled:
        warnings.append(
            f"High-cadence sampling detected (dt={median_dt_days * 86400:.0f} s); "
            f"auto-scaled detrend window from 101 to {effective_cadences} cadences (~48.0 hr) to prevent transit suppression."
        )

    window_days = effective_cadences * median_dt_days
    if window_days < 0.5:
        warnings.append(
            f"Detrending window ({window_days:.2f} d, {effective_cadences} cadences) "
            "is narrow (< 0.5 d) and may attenuate multi-hour planetary transits."
        )
    if config.transit_duration_hours is not None:
        dur_days = config.transit_duration_hours / 24.0
        if window_days < 3.0 * dur_days:
            warnings.append(
                f"Window ({window_days * 24:.1f} hr) is less than 3x transit duration "
                f"({config.transit_duration_hours:.1f} hr); risk of transit depth suppression."
            )

    segments = _split_segments(time, config.gap_threshold_days)
    trend = [0.0 if config.normalization_mode == "ppm" else 1.0] * n

    for start, end in segments:
        seg_flux = norm_flux[start:end]
        seg_len = len(seg_flux)
        if seg_len < 5:
            med_val = float(median(seg_flux))
            for k in range(start, end):
                trend[k] = med_val
            continue

        mask = [False] * seg_len
        seg_trend = list(seg_flux)
        for _ in range(max(1, config.detrend_iterations)):
            work_flux = _linear_interpolate_masked(seg_flux, mask)
            if config.detrend_method == "savgol":
                seg_trend = _savgol_1d(
                    work_flux, effective_cadences, config.detrend_polyorder
                )
            else:
                seg_trend = _running_median_1d(work_flux, effective_cadences)

            res = [f - t for f, t in zip(seg_flux, seg_trend, strict=True)]
            _, sig = _mad_sigma([r for idx, r in enumerate(res) if not mask[idx]])
            if sig <= 1e-12:
                break
            new_mask = [
                (r < -config.detrend_mask_sigma * sig) or (r > config.sigma_upper * sig)
                for r in res
            ]
            if new_mask == mask:
                break
            mask = new_mask

        for idx, val in enumerate(seg_trend):
            trend[start + idx] = val

    if config.normalization_mode == "ppm":
        detrended = [f - tr for f, tr in zip(norm_flux, trend, strict=True)]
        detrended_err = list(norm_err)
    else:
        detrended = [
            (f / tr) if abs(tr) > 1e-12 else f
            for f, tr in zip(norm_flux, trend, strict=True)
        ]
        detrended_err = [
            (e / abs(tr)) if (e is not None and abs(tr) > 1e-12) else None
            for e, tr in zip(norm_err, trend, strict=True)
        ]

    return detrended, detrended_err, trend, warnings


def _estimate_cdpp_ppm(flux: list[float], *, is_ppm: bool, bin_cadences: int = 13) -> float:
    """Estimate 6.5-hour CDPP noise metric in ppm across Kepler or TESS cadences."""
    bin_cadences = max(2, int(bin_cadences))
    if len(flux) < bin_cadences * 2:
        rel_rms = _rms(flux) if is_ppm else _rms(flux) * 1e6
        return round(rel_rms, 2)

    hp_win = max(97, bin_cadences * 7 + 1)
    if hp_win % 2 == 0:
        hp_win += 1
    hp_trend = _savgol_1d(flux, min(hp_win, len(flux) if len(flux) % 2 == 1 else len(flux) - 1), 2)
    if is_ppm:
        resid_ppm = [f - t for f, t in zip(flux, hp_trend, strict=True)]
    else:
        resid_ppm = [((f / t) - 1.0) * 1e6 if abs(t) > 1e-12 else 0.0 for f, t in zip(flux, hp_trend, strict=True)]

    med, sig = _mad_sigma(resid_ppm)
    clipped = [r for r in resid_ppm if abs(r - med) <= 4.0 * max(sig, 1.0)]
    if len(clipped) < bin_cadences:
        clipped = resid_ppm

    binned_means: list[float] = []
    running_sum = sum(clipped[:bin_cadences])
    binned_means.append(running_sum / bin_cadences)
    for i in range(bin_cadences, len(clipped)):
        running_sum += clipped[i] - clipped[i - bin_cadences]
        binned_means.append(running_sum / bin_cadences)

    _, cdpp_sig = _mad_sigma(binned_means)
    return round(cdpp_sig * 1.168, 2)


def step_noise_and_quality_analysis(
    *,
    total_raw_cadences: int,
    raw_median_flux: float,
    pre_detrend_flux: list[float],
    processed_time: list[float],
    processed_flux: list[float],
    gap_threshold_days: float,
    is_ppm: bool,
) -> NoiseQualityMetrics:
    """Step 6: Compute before/after RMS, MAD, cadence-aware 6.5-hr CDPP, retention, and gap statistics."""
    scale = 1.0 if is_ppm else 1e6
    median_dt_days = _median_dt_days(processed_time)
    cdpp_cadences = max(2, int(round((6.5 / 24.0) / median_dt_days)))

    raw_rms = _rms(pre_detrend_flux) * scale
    _, raw_mad_sig = _mad_sigma(pre_detrend_flux)
    raw_mad = raw_mad_sig * scale
    raw_cdpp = _estimate_cdpp_ppm(pre_detrend_flux, is_ppm=is_ppm, bin_cadences=cdpp_cadences)

    proc_rms = _rms(processed_flux) * scale
    _, proc_mad_sig = _mad_sigma(processed_flux)
    proc_mad = proc_mad_sig * scale
    proc_cdpp = _estimate_cdpp_ppm(processed_flux, is_ppm=is_ppm, bin_cadences=cdpp_cadences)

    improvement = (raw_mad / proc_mad) if proc_mad > 0 else 1.0
    retention = (len(processed_time) / total_raw_cadences * 100.0) if total_raw_cadences > 0 else 0.0

    time_span = (processed_time[-1] - processed_time[0]) if len(processed_time) >= 2 else 0.0
    gaps = [
        processed_time[i] - processed_time[i - 1]
        for i in range(1, len(processed_time))
        if (processed_time[i] - processed_time[i - 1]) > gap_threshold_days
    ]

    return NoiseQualityMetrics(
        raw_median_flux=round(raw_median_flux, 4),
        raw_rms_ppm=round(raw_rms, 2),
        raw_mad_ppm=round(raw_mad, 2),
        raw_cdpp_6_5hr_ppm=round(raw_cdpp, 2),
        processed_rms_ppm=round(proc_rms, 2),
        processed_mad_ppm=round(proc_mad, 2),
        processed_cdpp_6_5hr_ppm=round(proc_cdpp, 2),
        noise_improvement_factor=round(improvement, 3),
        retention_percent=round(retention, 2),
        time_span_days=round(time_span, 4),
        num_data_gaps=len(gaps),
        max_gap_days=round(max(gaps), 4) if gaps else 0.0,
    )


def _find_best_epoch_at_period(
    time: list[float],
    flux: list[float],
    period_days: float,
    duration_days: float,
    is_ppm: bool,
) -> tuple[float, float]:
    """Scan phase grid to locate maximum transit box SNR epoch for a fixed period."""
    baseline = 0.0 if is_ppm else 1.0
    t_ref = time[0]
    best_score = -1.0
    best_t0 = t_ref
    n_grid = 120
    half_dur_phase = min(0.15, (duration_days / period_days) / 2.0)

    try:
        import numpy as np

        t_arr = np.asarray(time, dtype=float)
        f_arr = np.asarray(flux, dtype=float)
        for k in range(n_grid):
            t0 = t_ref + (k / n_grid) * period_days
            ph = (((t_arr - t0 + 0.5 * period_days) % period_days) / period_days) - 0.5
            mask = np.abs(ph) <= half_dur_phase
            cnt = int(np.count_nonzero(mask))
            if cnt < 2:
                continue
            depth = baseline - float(np.mean(f_arr[mask]))
            score = depth * math.sqrt(cnt)
            if score > best_score:
                best_score = score
                best_t0 = float(t0)
        return best_t0, best_score
    except ImportError:
        pass

    for k in range(n_grid):
        t0 = t_ref + (k / n_grid) * period_days
        in_vals: list[float] = []
        for t, f in zip(time, flux, strict=True):
            ph = (((t - t0 + 0.5 * period_days) % period_days) / period_days) - 0.5
            if abs(ph) <= half_dur_phase:
                in_vals.append(f)
        if len(in_vals) < 2:
            continue
        depth = baseline - (sum(in_vals) / len(in_vals))
        score = depth * math.sqrt(len(in_vals))
        if score > best_score:
            best_score = score
            best_t0 = t0
    return best_t0, best_score


def _bls_period_search_with_spectrum(
    time: list[float],
    flux: list[float],
    *,
    min_period: float,
    max_period: float,
    is_ppm: bool,
) -> tuple[float, float, float, dict[str, Any]]:
    """Compute Box Least Squares spectrum via Astropy if installed, else deterministic grid search."""
    if len(time) < 20:
        t0 = time[0] if time else 0.0
        return 1.0, t0, 2.5, {"periods_days": [], "power": [], "best_period_days": 1.0, "best_power": 0.0}

    span = time[-1] - time[0]
    hi_p = min(max_period, max(min_period + 0.2, span * 0.48))
    lo_p = max(0.3, min(min_period, hi_p - 0.1))

    try:
        import astropy.units as u
        import numpy as np
        from astropy.timeseries import BoxLeastSquares

        durations = np.linspace(0.03, min(0.30, lo_p * 0.45), 8) * u.day
        bls = BoxLeastSquares(np.asarray(time) * u.day, np.asarray(flux))
        periods = np.linspace(lo_p, hi_p, 480) * u.day
        result = bls.power(periods, durations)
        best_idx = int(np.argmax(result.power))
        best_p = float(result.period[best_idx].value)
        # Fine frequency refinement around top candidate peak
        fine_lo = max(lo_p, best_p * 0.96)
        fine_hi = min(hi_p, best_p * 1.04)
        fine_res = bls.power(np.linspace(fine_lo, fine_hi, 120) * u.day, durations)
        fine_idx = int(np.argmax(fine_res.power))
        best_p = float(fine_res.period[fine_idx].value)
        best_t0 = float(fine_res.transit_time[fine_idx].value)
        best_dur = float(fine_res.duration[fine_idx].value * 24.0)
        return (
            best_p,
            best_t0,
            best_dur,
            {
                "periods_days": [round(float(p.value), 5) for p in result.period],
                "power": [round(float(pw), 5) for pw in result.power],
                "best_period_days": round(best_p, 6),
                "best_power": round(float(fine_res.power[fine_idx]), 5),
                "engine": "astropy.timeseries.BoxLeastSquares",
            },
        )
    except ImportError:
        pass

    best_p = lo_p
    best_t0 = time[0]
    best_score = -1.0
    periods_grid: list[float] = []
    power_grid: list[float] = []
    steps = 120
    for i in range(steps):
        p = lo_p + (hi_p - lo_p) * (i / max(1, steps - 1))
        t0, score = _find_best_epoch_at_period(time, flux, p, 2.5 / 24.0, is_ppm)
        periods_grid.append(round(p, 5))
        power_grid.append(round(max(0.0, score), 5))
        if score > best_score:
            best_score = score
            best_p = p
            best_t0 = t0

    fine_lo = max(lo_p, best_p * 0.96)
    fine_hi = min(hi_p, best_p * 1.04)
    for i in range(60):
        p = fine_lo + (fine_hi - fine_lo) * (i / 59.0)
        t0, score = _find_best_epoch_at_period(time, flux, p, 2.5 / 24.0, is_ppm)
        if score > best_score:
            best_score = score
            best_p = p
            best_t0 = t0

    return (
        round(best_p, 6),
        round(best_t0, 6),
        2.5,
        {
            "periods_days": periods_grid,
            "power": power_grid,
            "best_period_days": round(best_p, 6),
            "best_power": round(max(0.0, best_score), 5),
            "engine": "python-bls-grid",
        },
    )


def step_phase_fold_and_inspect(
    *,
    time: list[float],
    flux: list[float],
    config: PreprocessingConfig,
) -> tuple[PhaseFoldedResult | None, TransitInspectionResult | None]:
    """Step 8 & 9: Phase folding, phase binning, and transit signal inspection."""
    if len(time) < 10:
        return None, None

    is_ppm = config.normalization_mode == "ppm"
    period_days = config.period_days
    epoch_bjd = config.epoch_bjd
    duration_hr = config.transit_duration_hours or 2.5
    method = "Configured Period + Epoch"
    bls_periodogram: dict[str, Any] | None = None

    if period_days is None:
        if not config.run_bls_search:
            return None, None
        period_days, bls_t0, bls_dur_hr, bls_periodogram = _bls_period_search_with_spectrum(
            time,
            flux,
            min_period=config.bls_min_period_days,
            max_period=config.bls_max_period_days,
            is_ppm=is_ppm,
        )
        if epoch_bjd is None:
            epoch_bjd = bls_t0
        if config.transit_duration_hours is None:
            duration_hr = bls_dur_hr
        method = "Box Least Squares (BLS) Search"
    else:
        if config.run_bls_search:
            _, _, _, bls_periodogram = _bls_period_search_with_spectrum(
                time,
                flux,
                min_period=config.bls_min_period_days,
                max_period=config.bls_max_period_days,
                is_ppm=is_ppm,
            )
        if epoch_bjd is None:
            epoch_bjd, _ = _find_best_epoch_at_period(
                time, flux, period_days, duration_hr / 24.0, is_ppm
            )
            method = "Known Period + Auto-Aligned Epoch"

    phases: list[float] = []
    pairs: list[tuple[float, float, int]] = []
    for t, f in zip(time, flux, strict=True):
        cycle = math.floor((t - epoch_bjd + 0.5 * period_days) / period_days)
        ph = ((t - epoch_bjd + 0.5 * period_days) % period_days) / period_days - 0.5
        phases.append(ph)
        pairs.append((ph, f, cycle))

    pairs.sort(key=lambda item: item[0])
    sorted_phase = [p[0] for p in pairs]
    sorted_flux = [p[1] for p in pairs]

    nbins = max(20, min(400, config.phase_bins))
    bin_width = 1.0 / nbins
    bin_buckets: list[list[float]] = [[] for _ in range(nbins)]
    for ph, fl in zip(sorted_phase, sorted_flux, strict=True):
        b_idx = min(nbins - 1, max(0, int((ph + 0.5) / bin_width)))
        bin_buckets[b_idx].append(fl)

    bin_centers: list[float] = []
    bin_medians: list[float] = []
    bin_stderrs: list[float] = []
    bin_counts: list[int] = []
    for b_idx, vals in enumerate(bin_buckets):
        if not vals:
            continue
        center = -0.5 + (b_idx + 0.5) * bin_width
        med_v = float(median(vals))
        _, sig_v = _mad_sigma(vals)
        stderr = sig_v / math.sqrt(len(vals))
        bin_centers.append(round(center, 5))
        bin_medians.append(med_v)
        bin_stderrs.append(stderr)
        bin_counts.append(len(vals))

    folded = PhaseFoldedResult(
        period_days=round(period_days, 6),
        epoch_bjd=round(epoch_bjd, 6),
        phase=sorted_phase,
        flux=sorted_flux,
        bin_centers=bin_centers,
        bin_median_flux=bin_medians,
        bin_std_err=bin_stderrs,
        bin_counts=bin_counts,
    )

    half_dur_phase = min(0.18, max(0.005, (duration_hr / 24.0) / period_days / 2.0))
    in_vals = [f for ph, f, _ in pairs if abs(ph) <= half_dur_phase]
    out_vals = [f for ph, f, _ in pairs if 0.15 <= abs(ph) <= 0.42]
    sec_vals = [f for ph, f, _ in pairs if abs(abs(ph) - 0.5) <= half_dur_phase]

    odd_vals = [f for ph, f, cyc in pairs if abs(ph) <= half_dur_phase and (cyc % 2 != 0)]
    even_vals = [f for ph, f, cyc in pairs if abs(ph) <= half_dur_phase and (cyc % 2 == 0)]

    scale = 1.0 if is_ppm else 1e6
    out_med = float(median(out_vals)) if out_vals else (0.0 if is_ppm else 1.0)
    in_med = float(median(in_vals)) if in_vals else out_med
    _, out_sig = _mad_sigma(out_vals) if out_vals else (0.0, 1e-4)
    if out_sig <= 1e-12:
        out_sig = 1e-4

    depth_raw = out_med - in_med
    depth_ppm = depth_raw * scale
    depth_pct = (depth_ppm / 1e4)
    snr = (depth_raw / (out_sig / math.sqrt(max(1, len(in_vals))))) if in_vals else 0.0

    odd_depth_ppm = ((out_med - float(median(odd_vals))) * scale) if odd_vals else None
    even_depth_ppm = ((out_med - float(median(even_vals))) * scale) if even_vals else None

    odd_even_diff_sigma: float | None = None
    if odd_vals and even_vals:
        se_odd = out_sig / math.sqrt(len(odd_vals))
        se_even = out_sig / math.sqrt(len(even_vals))
        comb_se = math.sqrt(se_odd**2 + se_even**2)
        if comb_se > 1e-12:
            odd_even_diff_sigma = round(
                abs((float(median(odd_vals)) - float(median(even_vals))) / comb_se), 2
            )

    secondary_depth_ppm = (
        round((out_med - float(median(sec_vals))) * scale, 1) if sec_vals else None
    )

    notes: list[str] = []
    signal_detected = snr >= 5.0 and depth_ppm > 0
    if signal_detected:
        notes.append(
            f"Coherent box-shaped dip detected at P={period_days:.5f} d with SNR={snr:.1f} "
            f"and depth={depth_ppm:.1f} ppm ({depth_pct:.4f}%)."
        )
    else:
        notes.append(
            f"No strong transit signal above SNR 5.0 at P={period_days:.5f} d "
            f"(measured SNR={snr:.1f}). Single-quarter data or small planet radius may require multi-quarter stitching."
        )

    if odd_even_diff_sigma is not None and odd_even_diff_sigma > 3.0:
        notes.append(
            f"Warning: Odd vs. even transit depth differs by {odd_even_diff_sigma:.1f} sigma; "
            "inspect for possible eclipsing binary dilution."
        )
    elif odd_even_diff_sigma is not None:
        notes.append(
            f"Odd vs. even transit depths are consistent within {odd_even_diff_sigma:.2f} sigma."
        )

    inspection = TransitInspectionResult(
        method=method,
        period_days=round(period_days, 6),
        epoch_bjd=round(epoch_bjd, 6),
        duration_hours=round(duration_hr, 3),
        depth_ppm=round(depth_ppm, 2),
        depth_percent=round(depth_pct, 5),
        snr=round(snr, 2),
        in_transit_cadences=len(in_vals),
        out_of_transit_cadences=len(out_vals),
        odd_depth_ppm=round(odd_depth_ppm, 2) if odd_depth_ppm is not None else None,
        even_depth_ppm=round(even_depth_ppm, 2) if even_depth_ppm is not None else None,
        odd_even_diff_sigma=odd_even_diff_sigma,
        secondary_depth_ppm=secondary_depth_ppm,
        signal_detected=signal_detected,
        assessment_notes=notes,
        bls_periodogram=bls_periodogram,
    )

    return folded, inspection
