#!/usr/bin/env python3
"""Evaluate ENU TUM trajectory ATE/RMSE/median/P95/max against ground truth.

Clean-room NumPy evaluator (zero GPL `evo` API dependency, Invariant I7).
Reports both horizontal (2D ENU) and 3D error metrics plus the M02.3 `< 5 m`
horizontal ATE gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.mcap_io import read_tum_file

FloatArray = NDArray[np.float64]


def match_and_compute_errors(
    est_t: FloatArray,
    est_pos: FloatArray,
    gt_t: FloatArray,
    gt_pos: FloatArray,
    *,
    max_dt_s: float = 0.05,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Match estimated poses to nearest GT timestamp within ``max_dt_s``.

    Returns ``(matched_t, err_vec_enu, err_h)`` where ``err_vec_enu = est - gt``.
    """
    if est_t.size == 0 or gt_t.size == 0:
        raise ValueError("Estimated and ground-truth trajectories must be non-empty.")

    order = np.argsort(gt_t)
    gt_t_s = gt_t[order]
    gt_pos_s = gt_pos[order]

    matched_t: list[float] = []
    err_vecs: list[FloatArray] = []

    idx_hi = np.searchsorted(gt_t_s, est_t)
    for i, t_est in enumerate(est_t):
        hi = int(idx_hi[i])
        lo = hi - 1
        candidates: list[int] = []
        if 0 <= lo < gt_t_s.size:
            candidates.append(lo)
        if 0 <= hi < gt_t_s.size:
            candidates.append(hi)
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(float(gt_t_s[j] - t_est)))
        if abs(float(gt_t_s[best] - t_est)) <= max_dt_s:
            matched_t.append(float(t_est))
            err_vecs.append(est_pos[i] - gt_pos_s[best])

    if not err_vecs:
        raise ValueError(f"No timestamp matches found within max_dt_s={max_dt_s} s.")

    err_arr = np.vstack(err_vecs)
    err_h = np.hypot(err_arr[:, 0], err_arr[:, 1])
    return np.asarray(matched_t, dtype=np.float64), err_arr, err_h


def summarize_ate(
    est_t: FloatArray,
    est_pos: FloatArray,
    gt_t: FloatArray,
    gt_pos: FloatArray,
    *,
    max_dt_s: float = 0.05,
    gate_m: float = 5.0,
) -> dict[str, object]:
    """Compute horizontal, vertical, and 3D ATE statistics in ENU [m]."""
    matched_t, err_vec, err_h = match_and_compute_errors(
        est_t, est_pos, gt_t, gt_pos, max_dt_s=max_dt_s
    )
    err_3d = np.linalg.norm(err_vec, axis=1)
    err_u_abs = np.abs(err_vec[:, 2])

    rmse_h = float(np.sqrt(np.mean(err_h**2)))
    rmse_3d = float(np.sqrt(np.mean(err_3d**2)))
    rmse_u = float(np.sqrt(np.mean(err_vec[:, 2] ** 2)))

    return {
        "num_est_poses": int(est_t.size),
        "num_gt_poses": int(gt_t.size),
        "num_matched": int(matched_t.size),
        "max_dt_s": float(max_dt_s),
        "t_start_s": float(matched_t[0]),
        "t_end_s": float(matched_t[-1]),
        "mean_enu_m": [float(x) for x in np.mean(err_vec, axis=0)],
        "ate_h_rmse_m": rmse_h,
        "ate_h_mean_m": float(np.mean(err_h)),
        "ate_h_median_m": float(np.median(err_h)),
        "ate_h_p95_m": float(np.percentile(err_h, 95)),
        "ate_h_max_m": float(np.max(err_h)),
        "ate_u_rmse_m": rmse_u,
        "ate_u_median_m": float(np.median(err_u_abs)),
        "ate_u_p95_m": float(np.percentile(err_u_abs, 95)),
        "ate_3d_rmse_m": rmse_3d,
        "ate_3d_median_m": float(np.median(err_3d)),
        "ate_3d_p95_m": float(np.percentile(err_3d, 95)),
        "ate_3d_max_m": float(np.max(err_3d)),
        "gate_h_m": float(gate_m),
        "passed_h_gate": bool(rmse_h < gate_m),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute horizontal & 3D ATE comparing estimated ENU TUM vs GT TUM."
    )
    parser.add_argument("est_tum", type=Path, help="Estimated ENU TUM trajectory file.")
    parser.add_argument("gt_tum", type=Path, help="Ground-truth ENU TUM trajectory file.")
    parser.add_argument(
        "--max-dt", type=float, default=0.05, help="Max timestamp match delta [s] (default: 0.05)."
    )
    parser.add_argument(
        "--gate-m",
        type=float,
        default=5.0,
        help="Horizontal ATE RMSE pass threshold [m] (default: 5.0 for M02.3).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if horizontal ATE RMSE >= --gate-m.",
    )
    args = parser.parse_args()

    est_t, est_pos, _ = read_tum_file(args.est_tum)
    gt_t, gt_pos, _ = read_tum_file(args.gt_tum)
    summary = summarize_ate(est_t, est_pos, gt_t, gt_pos, max_dt_s=args.max_dt, gate_m=args.gate_m)
    print(json.dumps(summary, indent=2))
    if args.strict and not bool(summary["passed_h_gate"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
