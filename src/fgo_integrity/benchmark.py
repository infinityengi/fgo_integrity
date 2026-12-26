"""Pure NumPy + SciPy benchmark statistics engine for M06.

Clean-room Apache-2.0 evaluation module (zero GPL ``evo``, ``sklearn``, or
``pandas`` dependencies; Invariant I7). Computes ATE, RPE, mutually exclusive
Stanford integrity zones, exact Clopper-Pearson confidence intervals, Geyer
Initial Positive Sequence (IPS) autocorrelation-adjusted effective sample size
``n_eff``, detection delay / false alert rate, exact ROC/AUC, trajectory
Gaussian NLL / reliability calibration (ECE), hard-invariant checks (I3/I4/I5),
seed-level aggregation, CSV/JSON (+ conditional Parquet if ``pyarrow`` is
present) writers, and deterministic SHA-256 manifests (I8).
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta as beta_dist
from scipy.stats import norm as norm_dist
from scipy.stats import t as t_dist

from fgo_integrity.mcap_io import read_tum_file

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

# Common fault-free 1D Gaussian scale factor for PHMI = 1e-7 (two-sided tail).
K_REF: float = float(norm_dist.isf(0.5e-7))

DEFAULT_CALIBRATION_PROBS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
ARAIM_VARIANTS: frozenset[str] = frozenset({"m2_araim", "m3_hybrid"})


@dataclass(frozen=True)
class EpochSeries:
    """Matched per-epoch trajectory and integrity telemetry arrays."""

    variant: str
    t: FloatArray
    t_rel: FloatArray
    est_pos: FloatArray
    gt_pos: FloatArray
    err_enu: FloatArray
    err_h: FloatArray
    err_v: FloatArray
    err_3d: FloatArray
    hpl: FloatArray
    vpl: FloatArray
    hpl_unscaled: FloatArray
    vpl_unscaled: FloatArray
    hpl_floor: FloatArray
    vpl_floor: FloatArray
    pl_e: FloatArray
    pl_n: FloatArray
    pl_u: FloatArray
    chi2_stat: FloatArray
    max_ss_ratio: FloatArray
    mean_sigma_pr: FloatArray
    max_p_fault: FloatArray
    alert: BoolArray
    available: BoolArray
    bias_frozen: BoolArray
    num_excluded_fde: IntArray
    num_pr: IntArray
    num_doppler: IntArray
    clock_reset: BoolArray


@dataclass(frozen=True)
class StanfordCounts:
    """Mutually exclusive and exhaustive Stanford integrity zone counts."""

    n_total: int
    no: int
    su_safe: int
    su_above_al: int
    mi: int
    hmi: int
    coverage_rate: float
    availability_rate: float
    mi_rate: float
    hmi_rate: float

    def to_dict(self) -> dict[str, int | float]:
        """Convert Stanford counts and rates to a JSON-serializable dict."""
        return asdict(self)


def load_run_series(
    jsonl_path: Path,
    gt_tum_path: Path,
    *,
    max_dt_s: float = 0.05,
) -> EpochSeries:
    """Load an ``m02_headless_runner`` JSONL output and align it to GT TUM.

    Parameters
    ----------
    jsonl_path
        Per-epoch integrity telemetry JSONL emitted by ``m02_headless_runner``.
    gt_tum_path
        Ground-truth ENU TUM trajectory file.
    max_dt_s
        Maximum absolute timestamp matching tolerance in seconds.

    Returns
    -------
    EpochSeries
        Matched per-epoch arrays with errors computed as ``est - gt``.
    """
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"No telemetry epochs found in {jsonl_path}.")

    gt_t, gt_pos, _ = read_tum_file(gt_tum_path)
    if gt_t.size == 0:
        raise ValueError(f"Empty ground-truth TUM file: {gt_tum_path}.")
    order = np.argsort(gt_t)
    gt_t_s = gt_t[order]
    gt_pos_s = gt_pos[order]

    est_t_all = np.asarray([float(r["t"]) for r in records], dtype=np.float64)
    t0 = float(est_t_all[0])
    idx_hi = np.searchsorted(gt_t_s, est_t_all)

    matched_records: list[dict[str, Any]] = []
    matched_gt: list[FloatArray] = []
    for i, rec in enumerate(records):
        t_est = float(est_t_all[i])
        hi = int(idx_hi[i])
        lo = hi - 1
        candidates = [j for j in (lo, hi) if 0 <= j < gt_t_s.size]
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(float(gt_t_s[j] - t_est)))
        if abs(float(gt_t_s[best] - t_est)) <= max_dt_s:
            matched_records.append(rec)
            matched_gt.append(gt_pos_s[best])

    if not matched_records:
        raise ValueError(f"No GT matches within max_dt_s={max_dt_s} s for {jsonl_path}.")

    t_arr = np.asarray([float(r["t"]) for r in matched_records], dtype=np.float64)
    t_rel = t_arr - t0
    est_pos = np.asarray([r["pos_enu"] for r in matched_records], dtype=np.float64)
    gt_arr = np.vstack(matched_gt).astype(np.float64)
    err_enu = est_pos - gt_arr
    err_h = np.hypot(err_enu[:, 0], err_enu[:, 1])
    err_v = np.abs(err_enu[:, 2])
    err_3d = np.linalg.norm(err_enu, axis=1)

    def _fcol(key: str, default: float = 0.0) -> FloatArray:
        return np.asarray([float(r.get(key, default)) for r in matched_records], dtype=np.float64)

    def _bcol(key: str, default: bool = False) -> BoolArray:
        return np.asarray([bool(r.get(key, default)) for r in matched_records], dtype=np.bool_)

    def _icol(key: str, default: int = 0) -> IntArray:
        return np.asarray([int(r.get(key, default)) for r in matched_records], dtype=np.int64)

    variant = str(matched_records[0].get("variant", "unknown"))
    hpl = _fcol("hpl_m")
    vpl = _fcol("vpl_m")
    return EpochSeries(
        variant=variant,
        t=t_arr,
        t_rel=t_rel,
        est_pos=est_pos,
        gt_pos=gt_arr,
        err_enu=err_enu,
        err_h=err_h,
        err_v=err_v,
        err_3d=err_3d,
        hpl=hpl,
        vpl=vpl,
        hpl_unscaled=_fcol("hpl_unscaled_m", 0.0),
        vpl_unscaled=_fcol("vpl_unscaled_m", 0.0),
        hpl_floor=_fcol("hpl_floor_m", 0.0),
        vpl_floor=_fcol("vpl_floor_m", 0.0),
        pl_e=_fcol("pl_e_m", 0.0),
        pl_n=_fcol("pl_n_m", 0.0),
        pl_u=_fcol("pl_u_m", 0.0),
        chi2_stat=_fcol("chi2_stat", 0.0),
        max_ss_ratio=_fcol("max_ss_ratio", 0.0),
        mean_sigma_pr=_fcol("mean_sigma_pr_m", 0.0),
        max_p_fault=_fcol("max_p_fault", 0.0),
        alert=_bcol("alert"),
        available=_bcol("available"),
        bias_frozen=_bcol("bias_frozen"),
        num_excluded_fde=_icol("num_excluded_fde"),
        num_pr=_icol("num_pr"),
        num_doppler=_icol("num_doppler"),
        clock_reset=_bcol("clock_reset"),
    )


def compute_ate_metrics(
    err_enu: FloatArray,
    mask: BoolArray | None = None,
) -> dict[str, float]:
    """Compute horizontal, vertical, and 3D ATE summary metrics in meters."""
    arr = np.asarray(err_enu, dtype=np.float64)
    if mask is not None:
        arr = arr[np.asarray(mask, dtype=np.bool_)]
    if arr.shape[0] == 0:
        return {
            "n_epochs": 0.0,
            "ate_h_rmse_m": math.nan,
            "ate_h_median_m": math.nan,
            "ate_h_p95_m": math.nan,
            "ate_h_max_m": math.nan,
            "ate_v_rmse_m": math.nan,
            "ate_v_median_m": math.nan,
            "ate_v_p95_m": math.nan,
            "ate_3d_rmse_m": math.nan,
        }
    err_h = np.hypot(arr[:, 0], arr[:, 1])
    err_v = np.abs(arr[:, 2])
    err_3d = np.linalg.norm(arr, axis=1)
    return {
        "n_epochs": float(arr.shape[0]),
        "ate_h_rmse_m": float(np.sqrt(np.mean(err_h**2))),
        "ate_h_median_m": float(np.median(err_h)),
        "ate_h_p95_m": float(np.percentile(err_h, 95)),
        "ate_h_max_m": float(np.max(err_h)),
        "ate_v_rmse_m": float(np.sqrt(np.mean(err_v**2))),
        "ate_v_median_m": float(np.median(err_v)),
        "ate_v_p95_m": float(np.percentile(err_v, 95)),
        "ate_3d_rmse_m": float(np.sqrt(np.mean(err_3d**2))),
    }


def compute_rpe_metrics(
    t: FloatArray,
    est_pos: FloatArray,
    gt_pos: FloatArray,
    delta_s: float,
    *,
    tol_s: float = 0.25,
    mask: BoolArray | None = None,
) -> dict[str, float]:
    """Compute translational Relative Pose Error (RPE) over horizon ``delta_s``."""
    t_arr = np.asarray(t, dtype=np.float64)
    e_arr = np.asarray(est_pos, dtype=np.float64)
    g_arr = np.asarray(gt_pos, dtype=np.float64)
    n = t_arr.size
    if n < 2:
        return {
            "n_pairs": 0.0,
            "rpe_h_rmse_m": math.nan,
            "rpe_h_median_m": math.nan,
            "rpe_h_p95_m": math.nan,
            "rpe_3d_rmse_m": math.nan,
        }

    sel = np.ones(n, dtype=np.bool_) if mask is None else np.asarray(mask, dtype=np.bool_)
    targets = t_arr + float(delta_s)
    idx_hi = np.searchsorted(t_arr, targets)

    diffs: list[FloatArray] = []
    for i in range(n):
        if not sel[i]:
            continue
        hi = int(idx_hi[i])
        lo = hi - 1
        cands = [j for j in (lo, hi) if i < j < n]
        if not cands:
            continue
        best = min(cands, key=lambda j: abs(float(t_arr[j] - targets[i])))
        if abs(float(t_arr[best] - targets[i])) <= tol_s and sel[best]:
            d_est = e_arr[best] - e_arr[i]
            d_gt = g_arr[best] - g_arr[i]
            diffs.append(d_est - d_gt)

    if not diffs:
        return {
            "n_pairs": 0.0,
            "rpe_h_rmse_m": math.nan,
            "rpe_h_median_m": math.nan,
            "rpe_h_p95_m": math.nan,
            "rpe_3d_rmse_m": math.nan,
        }

    d_arr = np.vstack(diffs)
    rpe_h = np.hypot(d_arr[:, 0], d_arr[:, 1])
    rpe_3d = np.linalg.norm(d_arr, axis=1)
    return {
        "n_pairs": float(d_arr.shape[0]),
        "rpe_h_rmse_m": float(np.sqrt(np.mean(rpe_h**2))),
        "rpe_h_median_m": float(np.median(rpe_h)),
        "rpe_h_p95_m": float(np.percentile(rpe_h, 95)),
        "rpe_3d_rmse_m": float(np.sqrt(np.mean(rpe_3d**2))),
    }


def classify_stanford(
    err: FloatArray,
    pl: FloatArray,
    al_m: float,
) -> StanfordCounts:
    """Partition epochs into mutually exclusive Stanford integrity zones.

    Zones (exhaustive, summing to ``n_total``):
    - ``no``: Normal Operation (``err <= pl <= al_m``)
    - ``su_safe``: System Unavailable, bounded (``pl > al_m`` and ``err <= al_m``)
    - ``su_above_al``: System Unavailable, error above AL (``pl > al_m`` and ``err > al_m``)
    - ``mi``: Misleading Information (``pl < err <= al_m``)
    - ``hmi``: Hazardously Misleading Information (``pl <= al_m`` and ``err > al_m``)
    """
    e = np.asarray(err, dtype=np.float64)
    p = np.asarray(pl, dtype=np.float64)
    n_total = int(e.size)
    if n_total == 0:
        return StanfordCounts(
            n_total=0,
            no=0,
            su_safe=0,
            su_above_al=0,
            mi=0,
            hmi=0,
            coverage_rate=math.nan,
            availability_rate=math.nan,
            mi_rate=math.nan,
            hmi_rate=math.nan,
        )

    avail = p <= al_m
    no = int(np.sum(avail & (e <= p)))
    mi = int(np.sum(avail & (e > p) & (e <= al_m)))
    hmi = int(np.sum(avail & (e > al_m)))
    su_safe = int(np.sum((~avail) & (e <= al_m)))
    su_above_al = int(np.sum((~avail) & (e > al_m)))

    return StanfordCounts(
        n_total=n_total,
        no=no,
        su_safe=su_safe,
        su_above_al=su_above_al,
        mi=mi,
        hmi=hmi,
        coverage_rate=float(np.mean(e <= p)),
        availability_rate=float(np.mean(avail)),
        mi_rate=float(mi / n_total),
        hmi_rate=float(hmi / n_total),
    )


def clopper_pearson_ci(
    k: float,
    n: float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute exact two-sided Clopper-Pearson binomial confidence interval.

    Supports both integer counts and continuous effective counts
    ``k_eff = rate * n_eff`` for autocorrelation-adjusted intervals.
    """
    if n <= 0.0 or not math.isfinite(k) or not math.isfinite(n):
        return (math.nan, math.nan)
    k_c = max(0.0, min(float(k), float(n)))
    n_f = float(n)
    half = 0.5 * float(alpha)

    lo = 0.0 if k_c <= 0.0 else float(beta_dist.ppf(half, k_c, n_f - k_c + 1.0))
    hi = 1.0 if k_c >= n_f else float(beta_dist.ppf(1.0 - half, k_c + 1.0, n_f - k_c))
    return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))


def effective_sample_size_ips(
    x: FloatArray,
    *,
    max_lag: int | None = None,
) -> tuple[float, float]:
    """Estimate effective sample size via Geyer's Initial Positive Sequence.

    Parameters
    ----------
    x
        1D time series array.
    max_lag
        Optional upper limit on autocorrelation lag ``k``. Defaults to
        ``min(n // 2, 200)``.

    Returns
    -------
    tuple[float, float]
        ``(n_eff, tau_int)`` clamped to ``1.0 <= n_eff <= n`` and
        ``tau_int >= 1.0``.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return (0.0, math.nan)
    if n < 4:
        return (float(n), 1.0)

    centered = arr - float(np.mean(arr))
    var = float(np.dot(centered, centered)) / float(n)
    if var <= 1e-18:
        return (float(n), 1.0)

    lag_cap = min(n // 2, 200) if max_lag is None else max(1, min(int(max_lag), n - 1))
    # Biased autocorrelation estimator (guaranteed positive semi-definite sequence).
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=n_fft)
    acf_full = np.fft.irfft(spec * np.conjugate(spec), n=n_fft)[: lag_cap + 1]
    denom = float(acf_full[0])
    if denom <= 1e-18:
        return (float(n), 1.0)
    rho = acf_full / denom

    # Geyer Initial Positive Sequence: sum consecutive pairs rho[2m-1] + rho[2m] while > 0.
    tau_int = 1.0
    m = 1
    while 2 * m <= lag_cap:
        pair_sum = float(rho[2 * m - 1] + rho[2 * m])
        if pair_sum <= 0.0:
            break
        tau_int += 2.0 * pair_sum
        m += 1

    tau_int = max(1.0, tau_int)
    n_eff = max(1.0, min(float(n), float(n) / tau_int))
    return (n_eff, tau_int)


def bounding_rate_with_cis(
    err: FloatArray,
    pl: FloatArray,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute bounding rate with raw and IPS ``n_eff`` Clopper-Pearson CIs."""
    e = np.asarray(err, dtype=np.float64)
    p = np.asarray(pl, dtype=np.float64)
    n = int(e.size)
    if n == 0:
        return {
            "n_raw": 0.0,
            "rate": math.nan,
            "ci_raw_lo": math.nan,
            "ci_raw_hi": math.nan,
            "n_eff": 0.0,
            "tau_int": math.nan,
            "ci_neff_lo": math.nan,
            "ci_neff_hi": math.nan,
        }

    bounded = (e <= p).astype(np.float64)
    k = float(np.sum(bounded))
    rate = k / float(n)
    raw_lo, raw_hi = clopper_pearson_ci(k, float(n), alpha=alpha)

    # Fall back to normalized error ratio when binary indicator is constant.
    ips_series = bounded if float(np.var(bounded)) > 1e-12 else (e / np.maximum(p, 1e-6))
    n_eff, tau_int = effective_sample_size_ips(ips_series)
    neff_lo, neff_hi = clopper_pearson_ci(rate * n_eff, n_eff, alpha=alpha)
    return {
        "n_raw": float(n),
        "rate": rate,
        "ci_raw_lo": raw_lo,
        "ci_raw_hi": raw_hi,
        "n_eff": n_eff,
        "tau_int": tau_int,
        "ci_neff_lo": neff_lo,
        "ci_neff_hi": neff_hi,
    }


def compute_detection_metrics(
    t_rel: FloatArray,
    max_ss_ratio: FloatArray,
    fde_excl: IntArray,
    alert: BoolArray,
    attack_start_s: float | None,
    attack_end_s: float | None,
    *,
    warm_up_s: float = 10.0,
) -> dict[str, Any]:
    """Compute fault-detection delay, false alert rate, and attack TPR.

    Uses the alert-limit-independent fault trigger ``(fde_excl > 0) | (max_ss_ratio > 1.0)``
    while also reporting ``alert`` rate separately.
    """
    t = np.asarray(t_rel, dtype=np.float64)
    trigger = (np.asarray(fde_excl) > 0) | (np.asarray(max_ss_ratio, dtype=np.float64) > 1.0)
    alert_arr = np.asarray(alert, dtype=np.bool_)

    if attack_start_s is None or attack_end_s is None or attack_end_s <= attack_start_s:
        post_warm = t >= warm_up_s
        return {
            "detected": None,
            "detection_delay_s": None,
            "pre_attack_far": float(np.mean(trigger[post_warm])) if np.any(post_warm) else None,
            "pre_attack_alert_rate": (
                float(np.mean(alert_arr[post_warm])) if np.any(post_warm) else None
            ),
            "attack_tpr": None,
            "attack_alert_rate": None,
            "mean_fde_exclusions_attack": None,
            "bias_frozen_frac_attack": None,
        }

    pre_mask = (t >= warm_up_s) & (t < attack_start_s)
    atk_mask = (t >= attack_start_s) & (t <= attack_end_s)
    atk_triggers = t[atk_mask & trigger]
    detected = bool(atk_triggers.size > 0)
    delay = float(atk_triggers[0] - attack_start_s) if detected else None

    return {
        "detected": detected,
        "detection_delay_s": delay,
        "pre_attack_far": float(np.mean(trigger[pre_mask])) if np.any(pre_mask) else None,
        "pre_attack_alert_rate": float(np.mean(alert_arr[pre_mask])) if np.any(pre_mask) else None,
        "attack_tpr": float(np.mean(trigger[atk_mask])) if np.any(atk_mask) else None,
        "attack_alert_rate": float(np.mean(alert_arr[atk_mask])) if np.any(atk_mask) else None,
        "mean_fde_exclusions_attack": (
            float(np.mean(np.asarray(fde_excl)[atk_mask])) if np.any(atk_mask) else None
        ),
    }


def compute_roc_auc(
    scores: FloatArray,
    labels: BoolArray | IntArray,
) -> dict[str, Any]:
    """Compute exact ROC curve and AUC in pure NumPy (handles tied scores)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.bool_).ravel()
    valid = np.isfinite(s)
    s = s[valid]
    y = y[valid]

    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc": None,
            "tpr_at_fpr_05": None,
            "tpr_at_fpr_10": None,
            "fpr": [],
            "tpr": [],
            "thresholds": [],
        }

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order].astype(np.float64)

    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    threshold_idxs = np.r_[distinct_idx, s_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (threshold_idxs + 1).astype(np.float64) - tps

    fpr = np.r_[0.0, fps / float(n_neg)]
    tpr = np.r_[0.0, tps / float(n_pos)]
    thresholds = np.r_[math.inf, s_sorted[threshold_idxs]]

    auc = float(np.trapezoid(tpr, fpr))
    tpr_05 = float(np.interp(0.05, fpr, tpr))
    tpr_10 = float(np.interp(0.10, fpr, tpr))

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc": auc,
        "tpr_at_fpr_05": tpr_05,
        "tpr_at_fpr_10": tpr_10,
        "fpr": [float(v) for v in fpr],
        "tpr": [float(v) for v in tpr],
        "thresholds": [float(v) if math.isfinite(float(v)) else None for v in thresholds],
    }


def compute_trajectory_calibration(
    err_enu: FloatArray,
    hpl: FloatArray,
    vpl: FloatArray,
    pl_e: FloatArray,
    pl_n: FloatArray,
    pl_u: FloatArray,
    *,
    mask: BoolArray | None = None,
    probs: Sequence[float] = DEFAULT_CALIBRATION_PROBS,
) -> dict[str, Any]:
    """Compute implied Gaussian trajectory NLL, reliability curve, and ECE.

    Converts protection levels into implied 1-sigma bounds using the common
    fault-free scale factor ``K_REF = norm.isf(0.5e-7) ≈ 5.32672``.
    """
    e = np.asarray(err_enu, dtype=np.float64)
    hp = np.asarray(hpl, dtype=np.float64)
    vp = np.asarray(vpl, dtype=np.float64)
    pe = np.asarray(pl_e, dtype=np.float64)
    pn = np.asarray(pl_n, dtype=np.float64)
    pu = np.asarray(pl_u, dtype=np.float64)

    sel = np.ones(e.shape[0], dtype=np.bool_) if mask is None else np.asarray(mask, dtype=np.bool_)
    sel &= (hp > 0.0) & (vp > 0.0) & (pe > 0.0) & (pn > 0.0) & (pu > 0.0)
    if not np.any(sel):
        return {
            "n_epochs": 0,
            "k_ref": K_REF,
            "nll_h_gaussian": None,
            "nll_v_gaussian": None,
            "ece_h": None,
            "ece_v": None,
            "cov_h_at_pl": None,
            "cov_v_at_pl": None,
            "nominal_probs": list(probs),
            "empirical_h": [],
            "empirical_v": [],
        }

    ee = e[sel]
    err_h = np.hypot(ee[:, 0], ee[:, 1])
    err_v = np.abs(ee[:, 2])
    sig_e = np.maximum(pe[sel] / K_REF, 1e-3)
    sig_n = np.maximum(pn[sel] / K_REF, 1e-3)
    sig_u = np.maximum(pu[sel] / K_REF, 1e-3)
    sig_h = np.maximum(hp[sel] / (math.sqrt(2.0) * K_REF), 1e-3)

    # Diagonal 2D horizontal Gaussian NLL and 1D vertical Gaussian NLL.
    nll_h = float(
        np.mean(
            math.log(2.0 * math.pi)
            + np.log(sig_e)
            + np.log(sig_n)
            + 0.5 * ((ee[:, 0] / sig_e) ** 2 + (ee[:, 1] / sig_n) ** 2)
        )
    )
    nll_v = float(
        np.mean(0.5 * math.log(2.0 * math.pi) + np.log(sig_u) + 0.5 * (ee[:, 2] / sig_u) ** 2)
    )

    emp_h: list[float] = []
    emp_v: list[float] = []
    for p in probs:
        # 2D Rayleigh radius quantile for probability mass p: sigma_h * sqrt(-2 ln(1-p))
        q_h = sig_h * math.sqrt(-2.0 * math.log(max(1.0 - float(p), 1e-12)))
        q_v = sig_u * float(norm_dist.ppf(0.5 + 0.5 * float(p)))
        emp_h.append(float(np.mean(err_h <= q_h)))
        emp_v.append(float(np.mean(err_v <= q_v)))

    nom_arr = np.asarray(probs, dtype=np.float64)
    ece_h = float(np.mean(np.abs(np.asarray(emp_h) - nom_arr)))
    ece_v = float(np.mean(np.abs(np.asarray(emp_v) - nom_arr)))

    return {
        "n_epochs": int(ee.shape[0]),
        "k_ref": K_REF,
        "nll_h_gaussian": nll_h,
        "nll_v_gaussian": nll_v,
        "ece_h": ece_h,
        "ece_v": ece_v,
        "cov_h_at_pl": float(np.mean(err_h <= hp[sel])),
        "cov_v_at_pl": float(np.mean(err_v <= vp[sel])),
        "nominal_probs": [float(p) for p in probs],
        "empirical_h": emp_h,
        "empirical_v": emp_v,
    }


def check_run_invariants(
    series: EpochSeries,
    *,
    check_floor: bool = False,
    pl_max_m: float = 200.0,
) -> dict[str, Any]:
    """Verify hard system invariants I3, I4, and I5 on an epoch series."""
    pos_mask = series.hpl > 0.0
    i4_ge_max_viol = int(
        np.sum(pos_mask & (series.hpl < np.maximum(series.pl_e, series.pl_n) - 1e-4))
    )
    # In araim_monitor.hpp, insufficient satellites (<4) or failed covariance
    # sets hpl = pl_e = pl_n = pl_max_m (200.0 m sentinel); all other epochs
    # must satisfy exact Euclidean radial combination HPL = hypot(PL_E, PL_N).
    sentinel_mask = (
        (np.abs(series.hpl - pl_max_m) < 1e-6)
        & (np.abs(series.pl_e - pl_max_m) < 1e-6)
        & (np.abs(series.pl_n - pl_max_m) < 1e-6)
    )
    finite_pl_mask = pos_mask & (~sentinel_mask)
    i4_radial_viol = int(
        np.sum(finite_pl_mask & (np.abs(series.hpl - np.hypot(series.pl_e, series.pl_n)) > 1e-3))
    )
    i4_violations = i4_ge_max_viol + i4_radial_viol

    i3_violations = 0
    i5_violations = 0
    if check_floor:
        i3_h = (series.hpl_floor > 0.0) & (series.hpl < series.hpl_floor - 1e-4)
        i3_v = (series.vpl_floor > 0.0) & (series.vpl < series.vpl_floor - 1e-4)
        i3_violations = int(np.sum(i3_h | i3_v))

        i5_h = (series.hpl_unscaled > 0.0) & (series.hpl < series.hpl_unscaled - 1e-4)
        i5_v = (series.vpl_unscaled > 0.0) & (series.vpl < series.vpl_unscaled - 1e-4)
        i5_violations = int(np.sum(i5_h | i5_v))

    nan_count = int(
        np.sum(~np.isfinite(series.err_enu))
        + np.sum(~np.isfinite(series.hpl))
        + np.sum(~np.isfinite(series.vpl))
    )
    passed = (
        (i4_violations == 0) and (i3_violations == 0) and (i5_violations == 0) and (nan_count == 0)
    )
    return {
        "passed": passed,
        "i3_violations": i3_violations,
        "i4_violations": i4_violations,
        "i4_ge_max_violations": i4_ge_max_viol,
        "i4_radial_violations": i4_radial_viol,
        "i5_violations": i5_violations,
        "nan_count": nan_count,
    }


def evaluate_single_run(
    series: EpochSeries,
    *,
    scenario: str,
    tier: str,
    seed: int,
    attack_start_s: float | None = None,
    attack_end_s: float | None = None,
    val_window: tuple[float, float] = (145.0, 360.0),
    al_h_urban: float = 15.0,
    al_h_tight: float = 3.0,
    al_v_urban: float = 15.0,
    al_v_tight: float = 5.0,
    warm_up_s: float = 10.0,
) -> dict[str, Any]:
    """Compute a flat summary dictionary for a single benchmark run."""
    val_mask = (series.t_rel >= val_window[0]) & (series.t_rel <= val_window[1])
    has_attack = (
        attack_start_s is not None and attack_end_s is not None and attack_end_s > attack_start_s
    )
    atk_mask = (
        (series.t_rel >= attack_start_s) & (series.t_rel <= attack_end_s)
        if has_attack and attack_start_s is not None and attack_end_s is not None
        else np.zeros(series.t_rel.size, dtype=np.bool_)
    )

    ate_full = compute_ate_metrics(series.err_enu)
    ate_val = compute_ate_metrics(series.err_enu, val_mask)
    ate_atk = compute_ate_metrics(series.err_enu, atk_mask) if np.any(atk_mask) else None
    rpe_1s = compute_rpe_metrics(series.t, series.est_pos, series.gt_pos, 1.0)
    rpe_10s = compute_rpe_metrics(series.t, series.est_pos, series.gt_pos, 10.0)

    is_araim = series.variant in ARAIM_VARIANTS
    inv = (
        check_run_invariants(series, check_floor=(series.variant == "m3_hybrid"))
        if is_araim
        else {
            "passed": int(np.sum(~np.isfinite(series.err_enu))) == 0,
            "i3_violations": 0,
            "i4_violations": 0,
            "i5_violations": 0,
            "nan_count": int(np.sum(~np.isfinite(series.err_enu))),
        }
    )

    row: dict[str, Any] = {
        "tier": tier,
        "scenario": scenario,
        "seed": int(seed),
        "variant": series.variant,
        "n_epochs": int(series.t.size),
        "n_val_epochs": int(np.sum(val_mask)),
        "n_atk_epochs": int(np.sum(atk_mask)),
        "mean_num_pr": float(np.mean(series.num_pr)),
        "min_num_pr": int(np.min(series.num_pr)),
        "ate_h_rmse_m": ate_full["ate_h_rmse_m"],
        "ate_h_median_m": ate_full["ate_h_median_m"],
        "ate_h_p95_m": ate_full["ate_h_p95_m"],
        "ate_h_max_m": ate_full["ate_h_max_m"],
        "ate_v_rmse_m": ate_full["ate_v_rmse_m"],
        "ate_3d_rmse_m": ate_full["ate_3d_rmse_m"],
        "val_ate_h_rmse_m": ate_val["ate_h_rmse_m"],
        "val_ate_h_median_m": ate_val["ate_h_median_m"],
        "atk_ate_h_rmse_m": ate_atk["ate_h_rmse_m"] if ate_atk is not None else None,
        "atk_ate_h_median_m": ate_atk["ate_h_median_m"] if ate_atk is not None else None,
        "rpe_1s_h_rmse_m": rpe_1s["rpe_h_rmse_m"],
        "rpe_10s_h_rmse_m": rpe_10s["rpe_h_rmse_m"],
        "invariants_passed": bool(inv["passed"]),
        "i3_violations": int(inv["i3_violations"]),
        "i4_violations": int(inv["i4_violations"]),
        "i5_violations": int(inv["i5_violations"]),
        "nan_count": int(inv["nan_count"]),
    }

    if not is_araim:
        for key in (
            "med_hpl_m",
            "p95_hpl_m",
            "med_vpl_m",
            "cov_h_full",
            "cov_h_full_ci_raw_lo",
            "cov_h_full_ci_raw_hi",
            "cov_h_full_n_eff",
            "cov_h_full_tau_int",
            "cov_h_full_ci_neff_lo",
            "cov_h_full_ci_neff_hi",
            "cov_v_full",
            "cov_v_full_n_eff",
            "cov_h_val",
            "cov_v_val",
            "cov_h_atk",
            "cov_v_atk",
            "st_u_no",
            "st_u_su_safe",
            "st_u_su_above_al",
            "st_u_mi",
            "st_u_hmi",
            "st_u_avail",
            "st_t_no",
            "st_t_su_safe",
            "st_t_su_above_al",
            "st_t_mi",
            "st_t_hmi",
            "st_t_avail",
            "st_vu_hmi",
            "st_vt_hmi",
            "total_fde_excl",
            "bias_frozen_epochs",
            "detected",
            "detection_delay_s",
            "pre_attack_far",
            "attack_tpr",
            "nll_h_gaussian",
            "nll_v_gaussian",
            "ece_h",
            "ece_v",
        ):
            row[key] = None
        return row

    bh_full = bounding_rate_with_cis(series.err_h, series.hpl)
    bv_full = bounding_rate_with_cis(series.err_v, series.vpl)
    bh_val = bounding_rate_with_cis(series.err_h[val_mask], series.hpl[val_mask])
    bv_val = bounding_rate_with_cis(series.err_v[val_mask], series.vpl[val_mask])
    cov_h_atk = (
        float(np.mean(series.err_h[atk_mask] <= series.hpl[atk_mask])) if np.any(atk_mask) else None
    )
    cov_v_atk = (
        float(np.mean(series.err_v[atk_mask] <= series.vpl[atk_mask])) if np.any(atk_mask) else None
    )

    st_urban = classify_stanford(series.err_h, series.hpl, al_h_urban)
    st_tight = classify_stanford(series.err_h, series.hpl, al_h_tight)
    st_v_urban = classify_stanford(series.err_v, series.vpl, al_v_urban)
    st_v_tight = classify_stanford(series.err_v, series.vpl, al_v_tight)

    det = compute_detection_metrics(
        series.t_rel,
        series.max_ss_ratio,
        series.num_excluded_fde,
        series.alert,
        attack_start_s,
        attack_end_s,
        warm_up_s=warm_up_s,
    )
    cal = compute_trajectory_calibration(
        series.err_enu, series.hpl, series.vpl, series.pl_e, series.pl_n, series.pl_u
    )

    row.update(
        {
            "med_hpl_m": float(np.median(series.hpl)),
            "p95_hpl_m": float(np.percentile(series.hpl, 95)),
            "med_vpl_m": float(np.median(series.vpl)),
            "cov_h_full": bh_full["rate"],
            "cov_h_full_ci_raw_lo": bh_full["ci_raw_lo"],
            "cov_h_full_ci_raw_hi": bh_full["ci_raw_hi"],
            "cov_h_full_n_eff": bh_full["n_eff"],
            "cov_h_full_tau_int": bh_full["tau_int"],
            "cov_h_full_ci_neff_lo": bh_full["ci_neff_lo"],
            "cov_h_full_ci_neff_hi": bh_full["ci_neff_hi"],
            "cov_v_full": bv_full["rate"],
            "cov_v_full_n_eff": bv_full["n_eff"],
            "cov_h_val": bh_val["rate"],
            "cov_v_val": bv_val["rate"],
            "cov_h_atk": cov_h_atk,
            "cov_v_atk": cov_v_atk,
            "st_u_no": st_urban.no,
            "st_u_su_safe": st_urban.su_safe,
            "st_u_su_above_al": st_urban.su_above_al,
            "st_u_mi": st_urban.mi,
            "st_u_hmi": st_urban.hmi,
            "st_u_avail": st_urban.availability_rate,
            "st_t_no": st_tight.no,
            "st_t_su_safe": st_tight.su_safe,
            "st_t_su_above_al": st_tight.su_above_al,
            "st_t_mi": st_tight.mi,
            "st_t_hmi": st_tight.hmi,
            "st_t_avail": st_tight.availability_rate,
            "st_vu_hmi": st_v_urban.hmi,
            "st_vt_hmi": st_v_tight.hmi,
            "total_fde_excl": int(np.sum(series.num_excluded_fde)),
            "bias_frozen_epochs": int(np.sum(series.bias_frozen)),
            "detected": det["detected"],
            "detection_delay_s": det["detection_delay_s"],
            "pre_attack_far": det["pre_attack_far"],
            "attack_tpr": det["attack_tpr"],
            "nll_h_gaussian": cal["nll_h_gaussian"],
            "nll_v_gaussian": cal["nll_v_gaussian"],
            "ece_h": cal["ece_h"],
            "ece_v": cal["ece_v"],
        }
    )
    return row


def aggregate_seed_metrics(
    rows: Sequence[dict[str, Any]],
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    *,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Aggregate per-seed metrics into mean, IQR, percentiles, and 95% t-CI."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(col) for col in group_cols)
        groups.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(
        groups.keys(), key=lambda item: tuple("" if x is None else str(x) for x in item)
    ):
        items = groups[key]
        rec: dict[str, Any] = {col: val for col, val in zip(group_cols, key, strict=True)}
        rec["n_seeds"] = len(items)
        for mcol in metric_cols:
            vals = [
                float(it[mcol])
                for it in items
                if it.get(mcol) is not None and math.isfinite(float(it[mcol]))
            ]
            if not vals:
                rec[f"{mcol}_mean"] = None
                rec[f"{mcol}_std"] = None
                rec[f"{mcol}_median"] = None
                rec[f"{mcol}_iqr"] = None
                rec[f"{mcol}_p05"] = None
                rec[f"{mcol}_p95"] = None
                rec[f"{mcol}_ci95_lo"] = None
                rec[f"{mcol}_ci95_hi"] = None
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            if arr.size > 1 and std_v > 0.0:
                t_crit = float(t_dist.ppf(1.0 - 0.5 * alpha, df=arr.size - 1))
                half_w = t_crit * std_v / math.sqrt(float(arr.size))
            else:
                half_w = 0.0
            q25, q75 = np.percentile(arr, [25.0, 75.0])
            rec[f"{mcol}_mean"] = mean_v
            rec[f"{mcol}_std"] = std_v
            rec[f"{mcol}_median"] = float(np.median(arr))
            rec[f"{mcol}_iqr"] = float(q75 - q25)
            rec[f"{mcol}_p05"] = float(np.percentile(arr, 5.0))
            rec[f"{mcol}_p95"] = float(np.percentile(arr, 95.0))
            rec[f"{mcol}_ci95_lo"] = mean_v - half_w
            rec[f"{mcol}_ci95_hi"] = mean_v + half_w
        out.append(rec)
    return out


def sha256_file(path: Path) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_summary_tables(
    rows: Sequence[dict[str, Any]],
    out_dir: Path,
    stem: str,
) -> dict[str, Any]:
    """Write summary rows to CSV, JSON, and conditionally Parquet (if installed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"
    parquet_path = out_dir / f"{stem}.parquet"

    fieldnames: list[str] = []
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path.write_text(json.dumps(list(rows), indent=2), encoding="utf-8")

    parquet_written = False
    parquet_error: str | None = None
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        table = pa.Table.from_pylist(list(rows))
        pq.write_table(table, parquet_path)
        parquet_written = True
    except ModuleNotFoundError:
        parquet_error = "pyarrow not installed; wrote CSV and JSON fallback (D13)"

    return {
        "csv": str(csv_path),
        "json": str(json_path),
        "parquet": str(parquet_path) if parquet_written else None,
        "parquet_written": parquet_written,
        "parquet_note": parquet_error,
        "n_rows": len(rows),
    }


def write_i8_manifest(
    out_dir: Path,
    metadata: dict[str, Any],
    tracked_files: Iterable[Path],
) -> Path:
    """Write an Invariant I8 reproducibility manifest with SHA-256 digests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for p in sorted({Path(fp) for fp in tracked_files}, key=str):
        if p.exists() and p.is_file():
            file_hashes[str(p)] = sha256_file(p)
    payload = {
        "invariant": "I8",
        "metadata": metadata,
        "files_sha256": file_hashes,
    }
    manifest_path = out_dir / "manifest_i8.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path
