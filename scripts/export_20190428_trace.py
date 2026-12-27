#!/usr/bin/env python3
"""Export UrbanNav-HK-Data20190428 (RINEX + hksc1180.19n + IMU + GT) to M02 trace.

All timestamps are aligned to GPS-derived Unix time (``315964800 + wk*604800 + tow - 18``)
so GNSS epochs, 100 Hz IMU, SPAN-CPT GT, and Velodyne scans (via the exact
``ROS Time - GPS_unix = +2.9234 s`` offset in ``reference.csv``) share one clock.
Uses 2-iteration transmit-time geometry (subtracting satellite clock bias) and
a single epoch-0 INIT row with SPP position/velocity and Xsens +Y-Forward yaw.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import (
    C_LIGHT,
    ecef_to_enu,
    ecef_to_lla,
    lla_to_ecef,
    novatel_azimuth_to_enu_yaw,
    rot_enu_to_ecef,
    sagnac_rotate,
    sat_el_az,
    verify_yaw_against_velocity,
    wrap_to_pi,
)
from fgo_integrity.mcap_io import euler_rpy_to_quat_xyzw, write_tum_file
from fgo_integrity.rinex import (
    LAMBDA_L1_M,
    EphemerisRecord,
    compute_sat_state,
    parse_rinex3_nav,
    parse_rinex3_obs,
    saastamoinen_tropo_m,
    select_ephemeris,
)
from fgo_integrity.spp import solve_spp_sequence

GPS_EPOCH_UNIX_S = 315964800.0
SEC_PER_WEEK = 604800.0
LEAP_S = 18.0


def _gps_to_unix(week: int, tow: float) -> float:
    return GPS_EPOCH_UNIX_S + week * SEC_PER_WEEK + tow - LEAP_S


def _compute_sat_geometry(
    obs_pr_m: float,
    t_rx_gps_s: float,
    eph: EphemerisRecord,
    ref_ecef_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """Return ``(sat_pos_tx, sat_vel, clk_m, clk_drift_mps, el_rad, az_rad, tropo_m)``."""
    tau = obs_pr_m / C_LIGHT
    st = compute_sat_state(eph, t_rx_gps_s - tau)
    for _ in range(2):
        tau = float(np.linalg.norm(st.pos_ecef_m - ref_ecef_m)) / C_LIGHT
        t_tx = t_rx_gps_s - tau - st.clock_bias_s
        st = compute_sat_state(eph, t_tx)
    pos_sagnac = sagnac_rotate(st.pos_ecef_m, tau)
    el_rad, az_rad = sat_el_az(pos_sagnac, ref_ecef_m)
    alt_m = ecef_to_lla(ref_ecef_m)[2]
    tropo_m = saastamoinen_tropo_m(el_rad, alt_m)
    return (
        st.pos_ecef_m,
        st.vel_ecef_mps,
        C_LIGHT * st.clock_bias_s,
        C_LIGHT * st.clock_drift_sps,
        el_rad,
        az_rad,
        tropo_m,
    )


def _load_ref(
    ref_csv: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    ts, ros_ts, ecefs, quats, yaws = [], [], [], [], []
    with ref_csv.open("r", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            r = {k.strip(): v.strip() for k, v in raw.items() if k and v}
            t_u = _gps_to_unix(int(float(r["GPS Week"])), float(r["GPS TOW (s)"]))
            t_r = float(r["ROS Time (s)"])
            lat = math.radians(float(r["Latitude (deg)"]))
            lon = math.radians(float(r["Longitude (deg)"]))
            alt = float(r["Altitude (m)"])
            ecefs.append(lla_to_ecef(lat, lon, alt))
            roll = math.radians(float(r["Roll (deg)"]))
            pitch = math.radians(float(r["Pitch (deg)"]))
            yaw_enu = novatel_azimuth_to_enu_yaw(math.radians(float(r["Heading (deg)"])))
            quats.append(euler_rpy_to_quat_xyzw(roll, pitch, yaw_enu))
            yaws.append(yaw_enu)
            ts.append(t_u)
            ros_ts.append(t_r)
    t_arr = np.asarray(ts, dtype=np.float64)
    ros_arr = np.asarray(ros_ts, dtype=np.float64)
    ecef_arr = np.asarray(ecefs, dtype=np.float64)
    origin = ecef_arr[0].copy()
    enu_arr = np.asarray([ecef_to_enu(p, origin) for p in ecef_arr], dtype=np.float64)
    yaw_arr = np.asarray(yaws, dtype=np.float64)
    yc = verify_yaw_against_velocity(t_arr, enu_arr, yaw_arr)
    info = {
        "n_gt": int(t_arr.size),
        "t_start_unix": float(t_arr[0]),
        "t_end_unix": float(t_arr[-1]),
        "bag_to_trace_offset_s": round(float(np.median(t_arr - ros_arr)), 6),
        "yaw_mean_deg": round(yc.mean_abs_error_deg, 3),
        "yaw_p95_deg": round(yc.p95_abs_error_deg, 3),
        "yaw_passed": bool(yc.passed),
    }
    return t_arr, enu_arr, np.asarray(quats, dtype=np.float64), yaw_arr, origin, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Data20190428 M02 trace + GT TUM.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/urbannav_hk_20190428"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/mcap/urbannav_hk_20190428"))
    parser.add_argument("--min-el-deg", type=float, default=10.0)
    args = parser.parse_args()

    ref_t, ref_enu, ref_q, ref_yaws, origin_ecef, info = _load_ref(
        args.raw_dir / "imu_ref/reference.csv"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tum_file(args.out_dir / "gt_enu.tum", ref_t, ref_enu, ref_q)

    t_min, t_max = float(ref_t[0]) - 0.5, float(ref_t[-1]) + 0.5
    obs_epochs = [
        ep
        for ep in parse_rinex3_obs(args.raw_dir / "gnss/RINEX/COM3_190428_124409.obs")
        if t_min <= ep.unix_time_s <= t_max
    ]
    ephs = parse_rinex3_nav(args.raw_dir / "gnss/RINEX/hksc1180.19n")

    imu_rows: list[tuple[float, str]] = []
    with (args.raw_dir / "imu_ref/imu.csv").open("r", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            r = {k.strip(): v.strip() for k, v in raw.items() if k and v}
            t_u = _gps_to_unix(int(float(r["GPS Week"])), float(r["GPS TOW (s)"]))
            if t_min <= t_u <= t_max:
                imu_rows.append(
                    (
                        t_u,
                        f"IMU,{t_u:.6f},{float(r['Acceleration X (m/s^2)']):.6f},"
                        f"{float(r['Acceleration Y (m/s^2)']):.6f},"
                        f"{float(r['Acceleration Z (m/s^2)']):.6f},"
                        f"{float(r['Angular rate X (rad/s)']):.6f},"
                        f"{float(r['Angular rate Y (rad/s)']):.6f},"
                        f"{float(r['Angular rate Z (rad/s)']):.6f}",
                    )
                )

    spp_results = solve_spp_sequence(
        obs_epochs, ephs, origin_ecef=origin_ecef, min_elevation_deg=args.min_el_deg
    )
    lat0, lon0, _ = ecef_to_lla(origin_ecef)
    r_en = rot_enu_to_ecef(lat0, lon0).T
    spp0 = spp_results[0]
    init_pos = spp0.pos_enu_m if spp0.converged else np.zeros(3, dtype=np.float64)
    init_vel = (
        (r_en @ spp0.vel_ecef_mps)
        if (spp0.converged and spp0.vel_ecef_mps is not None)
        else np.zeros(3, dtype=np.float64)
    )
    # Xsens IMU is +X Right, +Y Forward, +Z Up (corr(acc_fwd, ay)=0.368, corr(dyaw, gz)=0.952)
    yaw_b2n = float(wrap_to_pi(float(ref_yaws[0]) - 0.5 * math.pi))
    init_q = euler_rpy_to_quat_xyzw(0.0, 0.0, yaw_b2n)

    lines = [
        "# UrbanNav-HK-Data20190428 clean-room M02 trace (Apache-2.0)",
        f"ORIGIN,{origin_ecef[0]:.6f},{origin_ecef[1]:.6f},{origin_ecef[2]:.6f}",
        "LEVER,0.000000,0.000000,0.000000",
        "SAT_FRAME,tx",
        f"INIT,{obs_epochs[0].unix_time_s:.6f},"
        f"{init_pos[0]:.6f},{init_pos[1]:.6f},{init_pos[2]:.6f},"
        f"{init_vel[0]:.6f},{init_vel[1]:.6f},{init_vel[2]:.6f},"
        f"{init_q[0]:.8f},{init_q[1]:.8f},{init_q[2]:.8f},{init_q[3]:.8f}",
    ]
    imu_i = 0
    n_ep = 0
    min_el_rad = math.radians(args.min_el_deg)
    last_ref_ecef = spp0.pos_ecef_m if spp0.converged else origin_ecef

    for ep, spp in zip(obs_epochs, spp_results, strict=True):
        while imu_i < len(imu_rows) and imu_rows[imu_i][0] <= ep.unix_time_s:
            lines.append(imu_rows[imu_i][1])
            imu_i += 1
        ref_ecef = spp.pos_ecef_m if spp.converged else last_ref_ecef
        if spp.converged:
            last_ref_ecef = spp.pos_ecef_m
        obs_l: list[str] = []
        for o in ep.obs:
            if o.sys != 0 or not math.isfinite(o.pseudorange_m) or o.pseudorange_m < 1e6:
                continue
            eph = select_ephemeris(ephs, o.sys, o.prn, ep.gps_time_s)
            if eph is None:
                continue
            sat_pos, sat_vel, clk_m, clk_d, el, az, tropo = _compute_sat_geometry(
                o.pseudorange_m, ep.gps_time_s, eph, ref_ecef
            )
            if el < min_el_rad:
                continue
            rr = -LAMBDA_L1_M * o.doppler_hz if math.isfinite(o.doppler_hz) else 0.0
            sig_pr = max(float(elevation_sigma_floor(el)), 1.5)
            obs_l.append(
                f"OBS,{ep.unix_time_s:.6f},{o.sys},{o.prn},0,{o.pseudorange_m:.6f},{rr:.6f},"
                f"{sat_pos[0]:.6f},{sat_pos[1]:.6f},{sat_pos[2]:.6f},"
                f"{sat_vel[0]:.6f},{sat_vel[1]:.6f},{sat_vel[2]:.6f},"
                f"{clk_m:.6f},{clk_d:.6f},0.000000,"
                f"{tropo:.6f},{sig_pr:.6f},0.250000,{o.cn0_dbhz:.3f},{el:.6f},{az:.6f},0"
            )
        if len(obs_l) < 4:
            continue
        lines.extend(obs_l)
        n_ep += 1

    (args.out_dir / "m02_trace.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    info["n_obs_epochs"] = n_ep
    info["n_imu_samples"] = len(imu_rows)
    info["init_yaw_b2n_deg"] = round(math.degrees(yaw_b2n), 3)
    info["spp0_converged"] = bool(spp0.converged)
    (args.out_dir / "export_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
