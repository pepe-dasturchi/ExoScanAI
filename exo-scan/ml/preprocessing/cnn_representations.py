"""Phase-folded 1D light-curve tensor representation builder for CNN transit classification.

Implements a 3-channel Shallue & Vanderburg (2018) style representation from preprocessed
Kepler/TESS light curves:
  Channel 0: Global phase-folded view [-0.5, 0.5] (full orbital context & secondary eclipses)
  Channel 1: Local transit-zoomed view [-2.5*dur/P, +2.5*dur/P] (U-shape vs V-shape ingress)
  Channel 2: Odd-minus-Even local phase residual view with sparse-bin support masking
             and interpolation so cadence gaps do not create Nyquist ringing artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Any

CANONICAL_CNN_PREPROCESSING_SPEC: dict[str, Any] = {
    "flux_channel": "pdcsap",
    "quality_mask_mode": "default",
    "normalization_mode": "median",
    "sigma_upper": 4.5,
    "sigma_lower": 8.0,
    "protect_coherent_dips": True,
    "detrend_method": "savgol",
    "detrend_window_cadences": 101,
    "detrend_window_hours": 48.0,
    "detrend_polyorder": 2,
    "detrend_iterations": 3,
    "view_length": 64,
    "sparse_bin_interpolation": "linear_with_odd_even_support_mask",
}


def validate_cnn_channels(
    channels: Any,
    *,
    expected_channels: int = 3,
    expected_length: int = 64,
) -> list[list[float]]:
    """Validate 3-channel CNN light-curve input shape [3, view_length] and finiteness."""
    if not isinstance(channels, list) or len(channels) != expected_channels:
        raise ValueError(
            f"lightcurve_channels must have {expected_channels} channels [global, local, odd_even]."
        )
    cleaned: list[list[float]] = []
    for ch_idx, ch in enumerate(channels):
        if not isinstance(ch, list) or len(ch) != expected_length:
            raise ValueError(
                f"CNN channel {ch_idx} must contain exactly {expected_length} bins "
                f"(got {len(ch) if isinstance(ch, list) else type(ch).__name__})."
            )
        row: list[float] = []
        for bin_idx, raw_val in enumerate(ch):
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric value at channel[{ch_idx}][{bin_idx}].") from exc
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value at channel[{ch_idx}][{bin_idx}].")
            row.append(val)
        cleaned.append(row)
    return cleaned


@dataclass(slots=True)
class LightCurveViewExample:
    """Prepared 1D CNN input representation linked to a KOI or TOI target."""

    kepoi_name: str
    kepid: int
    label: int
    source_fits: str
    channels: list[list[float]]
    tabular_features: dict[str, float | None]


def _bin_phase_series(
    phases: list[float],
    flux_centered: list[float],
    *,
    phase_min: float,
    phase_max: float,
    num_bins: int,
) -> tuple[list[float], list[int]]:
    """Bin phase-folded values into uniform bins and interpolate empty sparse bins linearly."""
    width = (phase_max - phase_min) / num_bins
    buckets: list[list[float]] = [[] for _ in range(num_bins)]
    for ph, fl in zip(phases, flux_centered, strict=True):
        if ph < phase_min or ph > phase_max:
            continue
        idx = min(num_bins - 1, max(0, int((ph - phase_min) / width)))
        buckets[idx].append(fl)

    counts = [len(b) for b in buckets]
    raw_vals: list[float | None] = [float(median(b)) if b else None for b in buckets]
    populated = [i for i, v in enumerate(raw_vals) if v is not None]
    if not populated:
        return [0.0] * num_bins, counts

    out: list[float] = [0.0] * num_bins
    first_i = populated[0]
    last_i = populated[-1]
    for i in range(0, first_i + 1):
        out[i] = float(raw_vals[first_i])  # type: ignore[arg-type]
    for i in range(last_i, num_bins):
        out[i] = float(raw_vals[last_i])  # type: ignore[arg-type]

    for pos in range(len(populated) - 1):
        i0 = populated[pos]
        i1 = populated[pos + 1]
        v0 = float(raw_vals[i0])  # type: ignore[arg-type]
        v1 = float(raw_vals[i1])  # type: ignore[arg-type]
        out[i0] = v0
        span = float(i1 - i0)
        for j in range(i0 + 1, i1):
            frac = (j - i0) / span
            out[j] = v0 + frac * (v1 - v0)
    out[last_i] = float(raw_vals[last_i])  # type: ignore[arg-type]
    return out, counts


def _normalize_view(view: list[float]) -> list[float]:
    if not view:
        return []
    med = float(median(view))
    shifted = [v - med for v in view]
    abs_devs = [abs(v) for v in shifted]
    mad = float(median(abs_devs))
    min_val = min(shifted)
    scale = max(abs(min_val), 1.4826 * mad, 1e-5)
    return [max(-2.5, min(2.5, v / scale)) for v in shifted]


def build_cnn_lightcurve_views(
    *,
    time: list[float],
    detrended_flux: list[float],
    period_days: float,
    epoch_bkjd: float,
    duration_hours: float,
    view_length: int = 64,
) -> list[list[float]]:
    """Transform preprocessed time/flux into a 3-channel fixed-length [3, view_length] tensor."""
    if not time or not detrended_flux or period_days <= 0:
        return [[0.0] * view_length for _ in range(3)]

    med_flux = float(median(detrended_flux))
    centered = [f - med_flux for f in detrended_flux]

    phases: list[float] = []
    odd_phases: list[float] = []
    odd_flux: list[float] = []
    even_phases: list[float] = []
    even_flux: list[float] = []

    for t, f in zip(time, centered, strict=True):
        cyc = math.floor((t - epoch_bkjd + 0.5 * period_days) / period_days)
        ph = ((t - epoch_bkjd + 0.5 * period_days) % period_days) / period_days - 0.5
        phases.append(ph)
        if cyc % 2 != 0:
            odd_phases.append(ph)
            odd_flux.append(f)
        else:
            even_phases.append(ph)
            even_flux.append(f)

    global_raw, _ = _bin_phase_series(
        phases, centered, phase_min=-0.5, phase_max=0.5, num_bins=view_length
    )
    global_norm = _normalize_view(global_raw)

    dur_phase = max(0.02, min(0.20, (duration_hours / 24.0) / period_days))
    half_win = min(0.45, max(0.04, 2.5 * dur_phase))
    local_raw, _ = _bin_phase_series(
        phases, centered, phase_min=-half_win, phase_max=half_win, num_bins=view_length
    )
    local_norm = _normalize_view(local_raw)

    odd_local, odd_counts = _bin_phase_series(
        odd_phases, odd_flux, phase_min=-half_win, phase_max=half_win, num_bins=view_length
    )
    even_local, even_counts = _bin_phase_series(
        even_phases, even_flux, phase_min=-half_win, phase_max=half_win, num_bins=view_length
    )
    scale = max(abs(min(local_raw)) if local_raw else 1e-4, 1e-4)

    # Only report odd-even difference when both phases have cadence coverage; attenuate unsupported edges
    has_odd_and_even = any(odd_counts) and any(even_counts)
    odd_even_diff: list[float] = []
    for o, e, oc, ec in zip(odd_local, even_local, odd_counts, even_counts, strict=True):
        if not has_odd_and_even:
            odd_even_diff.append(0.0)
        elif oc == 0 and ec == 0:
            odd_even_diff.append(0.0)
        elif oc == 0 or ec == 0:
            # Interpolated support only on one parity: dampened smoothly to avoid Nyquist ringing
            odd_even_diff.append(max(-2.5, min(2.5, 0.35 * (o - e) / scale)))
        else:
            odd_even_diff.append(max(-2.5, min(2.5, (o - e) / scale)))

    return [global_norm, local_norm, odd_even_diff]
