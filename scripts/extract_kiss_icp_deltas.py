#!/usr/bin/env python3
"""Overlay SE(3) LiDAR relative-pose deltas (LIDAR rows) onto a trace CSV (M03.3).

Supports two clean-room modes:
1. ``--tum-odom <traj.tum>``: computes body-frame relative SE(3) deltas between
   consecutive GNSS epochs from a TUM trajectory (e.g. GT-derived simulated
   LiDAR odometry for ablation studies), adding deterministic Gaussian noise
   and an optional corridor-degeneracy window (reduced ``lambda_min`` + drift).
2. ``--kiss-icp-dir <dir>``: optional loader for KISS-ICP output poses (`.txt`
   or `.tum`) when KISS-ICP has been run externally.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fgo_integrity.mcap_io import read_tum_file


def compute_relative_se3(
    p0: np.ndarray,
    q0_xyzw: np.ndarray,
    p1: np.ndarray,
    q1_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute body-frame relative transform ``T_0^{-1} T_1 = (dt, dq_xyzw)``."""
    r0 = Rotation.from_quat(q0_xyzw)
    r1 = Rotation.from_quat(q1_xyzw)
    dt_body = r0.inv().apply(p1 - p0)
    dq_xyzw = (r0.inv() * r1).as_quat()
    return np.asarray(dt_body, dtype=np.float64), np.asarray(dq_xyzw, dtype=np.float64)


def _match_tum_pose(
    t_s: float,
    tum_t: np.ndarray,
    tum_pos: np.ndarray,
    tum_quat: np.ndarray,
    max_dt_s: float = 0.25,
) -> tuple[np.ndarray, np.ndarray] | None:
    idx = int(np.searchsorted(tum_t, t_s))
    best_i = -1
    best_dt = max_dt_s + 1.0
    for cand in (idx - 1, idx):
        if 0 <= cand < tum_t.size:
            dt = abs(float(tum_t[cand]) - t_s)
            if dt < best_dt:
                best_dt = dt
                best_i = cand
    if best_i < 0 or best_dt > max_dt_s:
        return None
    return tum_pos[best_i], tum_quat[best_i]


def _load_kiss_icp_tum(kiss_dir: Path) -> Path:
    """Locate a TUM pose file produced by KISS-ICP or verify optional package."""
    candidates = sorted(kiss_dir.glob("*.tum")) + sorted(kiss_dir.glob("*poses*.txt"))
    if candidates:
        return candidates[0]
    try:
        importlib.import_module("kiss_icp")
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"No TUM pose files found in {kiss_dir}, and optional `kiss-icp` is not installed."
        ) from exc
    raise FileNotFoundError(f"No TUM pose file found in {kiss_dir}.")


def overlay_lidar_deltas(
    trace_in: Path,
    trace_out: Path,
    tum_odom: Path,
    *,
    seed: int = 42,
    trans_noise_m: float = 0.05,
    rot_noise_rad: float = 0.004,
    sigma_trans_m: float = 0.12,
    sigma_rot_rad: float = 0.015,
    nominal_eig: float = 250.0,
    degen_window_s: tuple[float, float] | None = None,
    degen_bias_mps: float = 8.0,
    degen_eig: float = 5.0,
) -> dict[str, int]:
    """Write ``trace_out`` copying ``trace_in`` plus ``LIDAR,...`` delta rows."""
    tum_t, tum_pos, tum_quat = read_tum_file(tum_odom)
    rng = np.random.default_rng(seed)

    # Collect unique OBS timestamps in order.
    obs_ts: list[float] = []
    seen_ts: set[str] = set()
    raw_lines = trace_in.read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        if line.startswith("OBS,"):
            cols = line.split(",")
            if len(cols) >= 2 and cols[1] not in seen_ts:
                seen_ts.add(cols[1])
                obs_ts.append(float(cols[1]))

    if not obs_ts:
        raise ValueError(f"No OBS epochs found in {trace_in}.")

    t0 = obs_ts[0]
    lidar_by_ts: dict[str, str] = {}
    prev_t: float | None = None
    prev_pose: tuple[np.ndarray, np.ndarray] | None = None
    n_nominal = 0
    n_degen = 0

    for t_cur in obs_ts:
        cur_pose = _match_tum_pose(t_cur, tum_t, tum_pos, tum_quat)
        if prev_pose is not None and prev_t is not None and cur_pose is not None:
            dt_s = max(1.0e-3, t_cur - prev_t)
            dt_body, dq_xyzw = compute_relative_se3(
                prev_pose[0], prev_pose[1], cur_pose[0], cur_pose[1]
            )
            dt_body = dt_body + rng.normal(0.0, trans_noise_m, size=3)
            rot_noise = Rotation.from_rotvec(rng.normal(0.0, rot_noise_rad, size=3))
            dq_noisy = (Rotation.from_quat(dq_xyzw) * rot_noise).as_quat()

            t_rel = t_cur - t0
            in_degen = (
                degen_window_s is not None and degen_window_s[0] <= t_rel <= degen_window_s[1]
            )
            if in_degen:
                dt_body[0] += degen_bias_mps * dt_s
                lam = float(degen_eig)
                n_degen += 1
            else:
                lam = float(nominal_eig)
                n_nominal += 1

            ts_key = f"{t_cur:.6f}"
            lidar_by_ts[ts_key] = (
                f"LIDAR,{ts_key},{dt_body[0]:.6f},{dt_body[1]:.6f},{dt_body[2]:.6f},"
                f"{dq_noisy[0]:.8f},{dq_noisy[1]:.8f},{dq_noisy[2]:.8f},{dq_noisy[3]:.8f},"
                f"{lam:.3f},{sigma_trans_m:.4f},{sigma_rot_rad:.4f}"
            )
        prev_t = t_cur
        prev_pose = cur_pose

    # Insert each LIDAR row inline alongside the matching epoch's OBS rows so
    # streaming CSV readers (findOrCreateEpoch) never create duplicate epochs.
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    header_comment = (
        f"# M03.3 LIDAR overlay (seed={seed}, nom_eig={nominal_eig}, "
        f"degen_window={degen_window_s}, degen_eig={degen_eig})"
    )
    out_lines: list[str] = [header_comment]
    emitted_ts: set[str] = set()
    for line in raw_lines:
        out_lines.append(line)
        if line.startswith("OBS,"):
            cols = line.split(",")
            if len(cols) >= 2:
                ts_key = f"{float(cols[1]):.6f}"
                if ts_key not in emitted_ts and ts_key in lidar_by_ts:
                    out_lines.append(lidar_by_ts[ts_key])
                    emitted_ts.add(ts_key)
    trace_out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {"n_lidar_rows": len(emitted_ts), "n_nominal": n_nominal, "n_degenerate": n_degen}


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlay SE(3) LIDAR delta rows onto a trace CSV.")
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--tum-odom", type=Path, help="TUM trajectory (GT-derived or odometry).")
    src.add_argument("--kiss-icp-dir", type=Path, help="Directory with KISS-ICP output poses.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trans-noise-m", type=float, default=0.05)
    parser.add_argument("--rot-noise-rad", type=float, default=0.004)
    parser.add_argument("--sigma-trans-m", type=float, default=0.12)
    parser.add_argument("--sigma-rot-rad", type=float, default=0.015)
    parser.add_argument("--nominal-eig", type=float, default=250.0)
    parser.add_argument(
        "--degen-window",
        type=str,
        default=None,
        help="Optional relative-time degeneracy window 't0,t1' in seconds.",
    )
    parser.add_argument("--degen-bias-mps", type=float, default=8.0)
    parser.add_argument("--degen-eig", type=float, default=5.0)
    args = parser.parse_args()

    tum_path = args.tum_odom if args.tum_odom is not None else _load_kiss_icp_tum(args.kiss_icp_dir)
    degen_win: tuple[float, float] | None = None
    if args.degen_window:
        a, b = args.degen_window.split(",", 1)
        degen_win = (float(a.strip()), float(b.strip()))

    stats = overlay_lidar_deltas(
        args.trace_in,
        args.trace_out,
        tum_path,
        seed=args.seed,
        trans_noise_m=args.trans_noise_m,
        rot_noise_rad=args.rot_noise_rad,
        sigma_trans_m=args.sigma_trans_m,
        sigma_rot_rad=args.sigma_rot_rad,
        nominal_eig=args.nominal_eig,
        degen_window_s=degen_win,
        degen_bias_mps=args.degen_bias_mps,
        degen_eig=args.degen_eig,
    )
    print(f"Wrote {args.trace_out}: {stats}")


if __name__ == "__main__":
    main()
