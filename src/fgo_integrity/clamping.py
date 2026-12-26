"""Monotone safety clamps for ML-predicted variances, fault priors, and conformal scales.

Implements SPEC.md invariants I3 and I5: learned components can only inflate
uncertainty and fault priors above physical lower bounds; they can never shrink
analytical protection levels below the baseline floor.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def elevation_sigma_floor(
    el_rad: FloatArray,
    sigma0: float = 1.0,
    a: float = 0.3,
    b: float = 0.3,
    min_el_deg: float = 5.0,
) -> FloatArray:
    """Compute the physical elevation-dependent pseudorange sigma floor (meters).

    Parameters
    ----------
    el_rad:
        Satellite elevation angles in radians.
    sigma0, a, b:
        Baseline noise model scaling coefficients.
    min_el_deg:
        Elevation clamp used to prevent division by zero near the horizon.
    """
    el_clamped = np.clip(np.asarray(el_rad, dtype=np.float64), np.deg2rad(min_el_deg), np.pi / 2.0)
    return np.asarray(sigma0 * np.sqrt(a**2 + (b / np.sin(el_clamped)) ** 2), dtype=np.float64)


def clamp_ml_predictions(
    sigma_hat: FloatArray,
    p_fault_hat: FloatArray,
    el_rad: FloatArray,
    *,
    sigma0: float = 1.0,
    a: float = 0.3,
    b: float = 0.3,
    sigma_max_m: float = 100.0,
    p_fault_min: float = 1e-5,
    p_fault_max: float = 1e-2,
) -> tuple[FloatArray, FloatArray]:
    """Clamp ML-predicted per-satellite sigmas and fault priors safely (Invariant I3).

    Non-finite inputs (`NaN`, `+inf`, `-inf`) safely fall back to conservative
    bounds (`sigma_max_m` and `p_fault_max`) rather than collapsing uncertainty.
    """
    floor = elevation_sigma_floor(el_rad, sigma0=sigma0, a=a, b=b)
    sig = np.asarray(sigma_hat, dtype=np.float64).copy()
    pf = np.asarray(p_fault_hat, dtype=np.float64).copy()

    sig = np.where(np.isfinite(sig), sig, sigma_max_m)
    pf = np.where(np.isfinite(pf), pf, p_fault_max)

    sig_clamped = np.clip(sig, floor, max(sigma_max_m, float(np.max(floor, initial=sigma_max_m))))
    pf_clamped = np.clip(pf, p_fault_min, p_fault_max)
    return sig_clamped, pf_clamped


def clamp_conformal_scale(scale: float, min_scale: float = 1.0, max_scale: float = 10.0) -> float:
    """Enforce conformal inflation scale ``s >= min_scale >= 1.0`` (Invariant I5)."""
    effective_min = max(1.0, float(min_scale))
    if not np.isfinite(scale):
        return effective_min
    return float(np.clip(scale, effective_min, max(effective_min, max_scale)))
