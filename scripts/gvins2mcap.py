#!/usr/bin/env python3
"""Convert a GVINS ROS 1 bag v2.0 into MCAP v0 (+ RTK-Fixed TUM GT & SPP check)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fgo_integrity.geodesy import ecef_to_enu, lla_to_ecef
from fgo_integrity.gvins import extract_gvins_bag
from fgo_integrity.mcap_io import (
    euler_rpy_to_quat_xyzw,
    write_rinex_epochs_to_mcap,
    write_tum_file,
)
from fgo_integrity.rinex import detect_clock_jumps
from fgo_integrity.spp import evaluate_spp_trajectory, solve_spp_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GVINS ROS 1 .bag to MCAP v0.")
    parser.add_argument("bag", type=Path, help="Input GVINS ROS 1 .bag file.")
    parser.add_argument("out_mcap", type=Path, help="Output .mcap path.")
    parser.add_argument("--out-gt-tum", type=Path, default=None, help="Optional RTK-Fixed TUM GT.")
    parser.add_argument("--out-ephem-json", type=Path, default=None, help="Optional ephem JSON.")
    parser.add_argument("--max-h-acc-m", type=float, default=0.05)
    parser.add_argument("--gnss-stride", type=int, default=1)
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument("--min-el-deg", type=float, default=15.0)
    parser.add_argument("--run-spp-check", action="store_true")
    args = parser.parse_args()

    ext = extract_gvins_bag(
        args.bag,
        max_h_acc_m=args.max_h_acc_m,
        gnss_stride=args.gnss_stride,
        include_imu=not args.no_imu,
    )
    mcap_sum = write_rinex_epochs_to_mcap(
        ext.epochs, args.out_mcap, imu_samples=ext.imu_samples or None
    )

    origin_ecef: np.ndarray | None = None
    gt_t: np.ndarray | None = None
    enu_pts: np.ndarray | None = None
    if ext.rtk_fixed:
        ecef_pts = np.vstack(
            [
                lla_to_ecef(math.radians(s.lat_deg), math.radians(s.lon_deg), s.alt_m)
                for s in ext.rtk_fixed
            ]
        )
        origin_ecef = ecef_pts[0]
        enu_pts = ecef_to_enu(ecef_pts, origin_ecef)
        gt_t = np.array([s.unix_time_s for s in ext.rtk_fixed], dtype=np.float64)
        if args.out_gt_tum is not None:
            quats = np.vstack(
                [
                    euler_rpy_to_quat_xyzw(0.0, 0.0, math.atan2(s.vel_n_mps, s.vel_e_mps))
                    for s in ext.rtk_fixed
                ]
            )
            write_tum_file(args.out_gt_tum, gt_t, enu_pts, quats)

    if args.out_ephem_json is not None:
        args.out_ephem_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_ephem_json.write_text(
            json.dumps([asdict(e) for e in ext.ephemerides], indent=2) + "\n", encoding="utf-8"
        )

    out: dict[str, Any] = {
        "num_gnss_epochs": len(ext.epochs),
        "num_imu_samples": len(ext.imu_samples),
        "pvt_total": ext.pvt_all_count,
        "pvt_rtk_fixed": len(ext.rtk_fixed),
        "num_ephem": len(ext.ephemerides),
        "num_clock_jumps": len(detect_clock_jumps(ext.epochs)),
        "mcap_summary": asdict(mcap_sum),
    }
    if args.run_spp_check and ext.ephemerides and origin_ecef is not None and gt_t is not None:
        assert enu_pts is not None
        spp = solve_spp_sequence(
            ext.epochs,
            ext.ephemerides,
            origin_ecef=origin_ecef,
            min_elevation_deg=args.min_el_deg,
        )
        ev = evaluate_spp_trajectory(spp, gt_t, enu_pts, max_time_diff_s=0.15)
        out["spp_converged"] = sum(1 for r in spp if r.converged)
        out["spp_eval"] = asdict(ev)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
