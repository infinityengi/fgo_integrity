r"""Offline GT-replay Online Adaptive Conformal Inference (ACI) drift diagnostic.

.. warning::
   **STRICTLY OFFLINE GROUND-TRUTH REPLAY ONLY (`SPEC.md` §5, `D5`).**
   Online ACI requires realized ground-truth errors at every epoch and must
   **never** be deployed online. Deployed `M3_hybrid` protection levels always
   use frozen offline split-conformal scales ``s_off >= 1.0`` (Invariant `I5`).

Clean-room Apache-2.0 NumPy-only implementation of Gibbs & Candès (2021),
*Adaptive Conformal Inference Under Distribution Shift* (NeurIPS 2021):

.. math::
   \alpha_{t+1} = \mathrm{clip}(\alpha_t + \gamma (\alpha - \mathrm{err}_t),\; 0,\; 1)

with hard monotone conformal clamping ``s_t >= 1.0`` enforced at every step
via :func:`fgo_integrity.clamping.clamp_conformal_scale` (Invariant `I5`).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.clamping import clamp_conformal_scale

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ACIConfig:
    """Configuration for offline GT-replay Online ACI drift diagnostics.

    Parameters
    ----------
    alpha:
        Target miscoverage level in ``(0, 1)`` (e.g. ``0.05`` for 95% nominal coverage).
    gamma:
        Positive adaptation step size controlling responsiveness to drift.
    window_size:
        Causal sliding-window length (in valid epochs) for empirical nonconformity
        quantiles. ``None`` uses an expanding window over all prior valid epochs.
    init_scale:
        Cold-start scale emitted before any valid history exists (always clamped
        to ``>= max(1.0, min_scale)`` per Invariant `I5`).
    min_scale:
        Lower bound on conformal scale (hard-floored at ``1.0`` per Invariant `I5`).
    max_scale:
        Upper safety cap on conformal scale (finite, ``>= max(1.0, min_scale)``).
    eps:
        Positive denominator guard for zero/tiny protection levels.
    """

    alpha: float = 0.05
    gamma: float = 0.05
    window_size: int | None = 120
    init_scale: float = 1.0
    min_scale: float = 1.0
    max_scale: float = 10.0
    eps: float = 1e-6


@dataclass(frozen=True)
class ACIResult:
    """Per-epoch outputs and summary statistics from offline GT-replay ACI."""

    alpha_t: FloatArray
    alpha_next: FloatArray
    scale_t: FloatArray
    raw_quantile_t: FloatArray
    pl_aci: FloatArray
    err_ind: FloatArray
    score_t: FloatArray
    valid: BoolArray
    alpha_target: float
    gamma: float
    n_valid: int
    coverage_rate: float
    miscoverage_rate: float
    median_scale: float
    p95_scale: float
    max_scale_used: float

    def to_summary_dict(self) -> dict[str, float | int | None]:
        """Return a JSON-serializable summary dictionary (NaNs encoded as ``None``)."""

        def _opt(val: float) -> float | None:
            return float(val) if math.isfinite(val) else None

        return {
            "alpha_target": float(self.alpha_target),
            "gamma": float(self.gamma),
            "n_total": int(self.scale_t.size),
            "n_valid": int(self.n_valid),
            "coverage_rate": _opt(self.coverage_rate),
            "miscoverage_rate": _opt(self.miscoverage_rate),
            "median_scale": _opt(self.median_scale),
            "p95_scale": _opt(self.p95_scale),
            "max_scale_used": _opt(self.max_scale_used),
            "min_scale_used": (
                _opt(float(np.min(self.scale_t[self.valid]))) if self.n_valid > 0 else None
            ),
            "mean_alpha_t": (
                _opt(float(np.mean(self.alpha_t[self.valid]))) if self.n_valid > 0 else None
            ),
            "final_alpha_next": (
                _opt(float(self.alpha_next[-1])) if self.alpha_next.size else None
            ),
        }


def _effective_bounds(min_scale: float, max_scale: float) -> tuple[float, float]:
    eff_min = max(1.0, float(min_scale)) if math.isfinite(min_scale) else 1.0
    eff_max = max(eff_min, float(max_scale)) if math.isfinite(max_scale) else max(eff_min, 10.0)
    return eff_min, eff_max


def aci_step_alpha(
    alpha_t: float,
    err_t: float,
    alpha_target: float,
    gamma: float,
) -> float:
    """Apply one Gibbs & Candès (2021) ACI update with NaN-safe clipping.

    Computes ``clip(alpha_t + gamma * (alpha_target - err_t), 0.0, 1.0)``.
    If any input is non-finite, holds ``alpha_t`` (clipped to ``[0, 1]``).
    """
    if not math.isfinite(alpha_t):
        base = float(np.clip(alpha_target, 0.0, 1.0)) if math.isfinite(alpha_target) else 0.05
        return base
    a_cur = float(np.clip(alpha_t, 0.0, 1.0))
    if not (math.isfinite(err_t) and math.isfinite(alpha_target) and math.isfinite(gamma)):
        return a_cur
    return float(np.clip(a_cur + gamma * (alpha_target - err_t), 0.0, 1.0))


def conformal_quantile_from_scores(
    history: FloatArray,
    alpha_t: float,
    *,
    fallback_scale: float = 1.0,
    min_scale: float = 1.0,
    max_scale: float = 10.0,
) -> tuple[float, float]:
    """Map adaptive miscoverage level ``alpha_t`` to ``(raw_quantile, clamped_scale)``.

    Non-finite entries in ``history`` are ignored. The returned ``clamped_scale``
    is strictly finite and satisfies ``clamped_scale >= max(1.0, min_scale)`` (I5).
    """
    eff_min, eff_max = _effective_bounds(min_scale, max_scale)
    arr = np.asarray(history, dtype=np.float64).ravel()
    finite_scores = arr[np.isfinite(arr)]

    if not math.isfinite(alpha_t):
        raw = eff_max
    elif finite_scores.size == 0:
        raw = float(fallback_scale) if math.isfinite(fallback_scale) else eff_max
    elif alpha_t <= 0.0:
        raw = eff_max
    elif alpha_t >= 1.0:
        raw = 0.0
    else:
        n = int(finite_scores.size)
        rank = math.ceil((n + 1) * (1.0 - float(alpha_t)))
        if rank > n:
            raw = math.inf
        elif rank <= 0:
            raw = 0.0
        else:
            ordered = np.sort(finite_scores)
            raw = float(ordered[rank - 1])

    safe_for_clamp = eff_max if (math.isinf(raw) and raw > 0.0) else raw
    clamped = clamp_conformal_scale(safe_for_clamp, min_scale=eff_min, max_scale=eff_max)
    return raw, clamped


def run_online_aci(
    errors: NDArray[np.floating[Any]],
    pl_unscaled: NDArray[np.floating[Any]],
    *,
    config: ACIConfig | None = None,
    init_scores: NDArray[np.floating[Any]] | None = None,
) -> ACIResult:
    """Run causal offline GT-replay Online ACI on a 1D error/PL sequence.

    Strictly causal replay: at epoch ``t``, ``scale_t`` is computed solely from
    prior valid nonconformity scores (``< t``) and ``alpha_t`` before observing
    ``err_t = 1[errors[t] > scale_t * pl_unscaled[t]]``. Non-finite errors or
    non-finite/non-positive protection levels are skipped safely without
    corrupting ``alpha_t`` or score history, while still emitting a clamped
    ``scale_t >= 1.0`` (Invariant `I5`).

    Parameters
    ----------
    errors:
        1D ground-truth position error magnitudes (e.g. horizontal or vertical [m]).
    pl_unscaled:
        1D pre-conformal protection levels [m] aligned with ``errors``.
    config:
        Optional :class:`ACIConfig`; defaults to ``alpha=0.05, gamma=0.05, window_size=120``.
    init_scores:
        Optional prior finite nonconformity ratios used to warm-start the causal window.

    Returns
    -------
    ACIResult
        Deterministic per-epoch trajectory and aggregate summary statistics.
    """
    cfg = ACIConfig() if config is None else config
    if not (math.isfinite(cfg.alpha) and 0.0 < cfg.alpha < 1.0):
        raise ValueError(f"ACIConfig.alpha must lie in (0, 1); got {cfg.alpha}.")
    if not (math.isfinite(cfg.gamma) and cfg.gamma > 0.0):
        raise ValueError(f"ACIConfig.gamma must be finite and positive; got {cfg.gamma}.")
    if cfg.window_size is not None and cfg.window_size < 1:
        raise ValueError(f"ACIConfig.window_size must be >= 1 or None; got {cfg.window_size}.")
    if not (math.isfinite(cfg.eps) and cfg.eps > 0.0):
        raise ValueError(f"ACIConfig.eps must be finite and positive; got {cfg.eps}.")

    err_arr = np.asarray(errors, dtype=np.float64)
    pl_arr = np.asarray(pl_unscaled, dtype=np.float64)
    if err_arr.ndim != 1 or pl_arr.ndim != 1:
        raise ValueError("errors and pl_unscaled must be 1D arrays.")
    if err_arr.shape != pl_arr.shape:
        raise ValueError(
            f"errors and pl_unscaled shape mismatch: {err_arr.shape} vs {pl_arr.shape}."
        )

    eff_min, eff_max = _effective_bounds(cfg.min_scale, cfg.max_scale)
    init_scale = clamp_conformal_scale(cfg.init_scale, min_scale=eff_min, max_scale=eff_max)

    n = int(err_arr.size)
    alpha_t_arr = np.empty(n, dtype=np.float64)
    alpha_next_arr = np.empty(n, dtype=np.float64)
    scale_t_arr = np.empty(n, dtype=np.float64)
    raw_q_arr = np.empty(n, dtype=np.float64)
    pl_aci_arr = np.full(n, np.nan, dtype=np.float64)
    err_ind_arr = np.full(n, np.nan, dtype=np.float64)
    score_arr = np.full(n, np.nan, dtype=np.float64)
    valid_arr = np.zeros(n, dtype=np.bool_)

    history: deque[float] = deque(maxlen=cfg.window_size)
    if init_scores is not None:
        seed_arr = np.asarray(init_scores, dtype=np.float64).ravel()
        for val in seed_arr:
            fv = float(val)
            if math.isfinite(fv):
                history.append(max(0.0, fv))

    alpha_cur = float(np.clip(cfg.alpha, 0.0, 1.0))

    for t in range(n):
        hist_arr = np.fromiter(history, dtype=np.float64, count=len(history))
        raw_q, s_t = conformal_quantile_from_scores(
            hist_arr,
            alpha_cur,
            fallback_scale=init_scale,
            min_scale=eff_min,
            max_scale=eff_max,
        )
        alpha_t_arr[t] = alpha_cur
        raw_q_arr[t] = raw_q
        scale_t_arr[t] = s_t

        e_val = float(err_arr[t])
        p_val = float(pl_arr[t])
        if math.isfinite(e_val) and math.isfinite(p_val) and p_val > 0.0:
            valid_arr[t] = True
            pl_pred = s_t * p_val
            pl_aci_arr[t] = pl_pred
            miscovered = 1.0 if e_val > pl_pred else 0.0
            err_ind_arr[t] = miscovered
            ratio = max(e_val, 0.0) / max(p_val, cfg.eps)
            score_arr[t] = ratio

            alpha_cur = aci_step_alpha(alpha_cur, miscovered, cfg.alpha, cfg.gamma)
            history.append(ratio)
        else:
            alpha_cur = aci_step_alpha(alpha_cur, math.nan, cfg.alpha, cfg.gamma)

        alpha_next_arr[t] = alpha_cur

    n_valid = int(np.sum(valid_arr))
    if n_valid > 0:
        valid_err_ind = err_ind_arr[valid_arr]
        valid_scales = scale_t_arr[valid_arr]
        miscov = float(np.mean(valid_err_ind))
        cov = 1.0 - miscov
        med_scale = float(np.median(valid_scales))
        p95_scale = float(np.percentile(valid_scales, 95.0))
        max_used = float(np.max(valid_scales))
    else:
        miscov = math.nan
        cov = math.nan
        med_scale = math.nan
        p95_scale = math.nan
        max_used = math.nan

    return ACIResult(
        alpha_t=alpha_t_arr,
        alpha_next=alpha_next_arr,
        scale_t=scale_t_arr,
        raw_quantile_t=raw_q_arr,
        pl_aci=pl_aci_arr,
        err_ind=err_ind_arr,
        score_t=score_arr,
        valid=valid_arr,
        alpha_target=float(cfg.alpha),
        gamma=float(cfg.gamma),
        n_valid=n_valid,
        coverage_rate=cov,
        miscoverage_rate=miscov,
        median_scale=med_scale,
        p95_scale=p95_scale,
        max_scale_used=max_used,
    )
