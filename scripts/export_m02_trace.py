#!/usr/bin/env python3
"""Export MCAP/RINEX GNSS + broadcast nav + Xsens IMU CSV to M02 C++ CSV trace.

Produces the exact CSV schema consumed by
``ros2_ws/src/fgo_integrity_core/src/m02_headless_runner.cpp``:

- ``ORIGIN,ecef_x_m,ecef_y_m,ecef_z_m``
- ``LEVER,lx_m,ly_m,lz_m``
- ``SAT_FRAME,tx`` (or ``sagnac`` when ``--sat-frame sagnac``)
- ``IMU,timestamp_s,ax_mps2,ay_mps2,az_mps2,gx_radps,gy_radps,gz_radps``
- ``INIT,timestamp_s,e,n,u,ve,vn,vu,qx,qy,qz,qw``
- ``OBS,timestamp_s,sys,prn,signal,pseudorange_m,range_rate_mps,sat_x_m,sat_y_m,sat_z_m,
  sat_vx_mps,sat_vy_mps,sat_vz_mps,sat_clk_bias_m,sat_clk_drift_mps,iono_m,tropo_m,
  sigma_pr_m,sigma_rr_mps,cn0_dbhz,el_rad,az_rad,excluded``

Default ``--init-mode spp`` uses zero ground-truth state leakage: epoch-0 ENU position
and velocity come from SPP (with Doppler velocity), and attitude comes from the first
IMU sample quaternion. The only GT value used by default is the shared WGS-84 ENU
anchor ``ORIGIN`` so ``eval_tum_ate.py`` evaluates in the same frame as ``gt_enu.tum``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import (
    C_LIGHT,
    ecef_to_enu,
    ecef_to_lla,
    rot_enu_to_ecef,
    sagnac_rotate,
    sat_el_az,
    wrap_to_pi,
)
from fgo_integrity.mcap_io import (
    ImuSample,
    euler_rpy_to_quat_xyzw,
    parse_novatel_span_txt,
    read_gnss_mcap,
)
from fgo_integrity.rinex import (
    LAMBDA_L1_M,
    EphemerisRecord,
    GnssEpoch,
    compute_sat_state,
    parse_rinex3_nav,
    parse_rinex3_obs,
    saastamoinen_tropo_m,
    select_ephemeris,
)
from fgo_integrity.spp import solve_spp_sequence

FloatArray = NDArray[np.float64]


def load_ros_imu_csv(
    csv_path: str | Path,
    *,
    t_min_s: float = -math.inf,
    t_max_s: float = math.inf,
) -> list[ImuSample]:
    """Load ROS ``sensor_msgs/Imu`` CSV (e.g. UrbanNav Xsens MTi-10 export)."""
    samples: list[ImuSample] = []
    with Path(csv_path).open("r", encoding="utf-8", errors="replace", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            raw_stamp = row.get("field.header.stamp") or row.get("%time")
            if raw_stamp is None:
                raise ValueError(f"Missing timestamp column in IMU CSV: {csv_path}")
            t_s = int(raw_stamp) * 1e-9 if "." not in raw_stamp else float(raw_stamp)
            if t_s < t_min_s or t_s > t_max_s:
                continue
            acc = np.array(
                [
                    float(row["field.linear_acceleration.x"]),
                    float(row["field.linear_acceleration.y"]),
                    float(row["field.linear_acceleration.z"]),
                ],
                dtype=np.float64,
            )
            gyro = np.array(
                [
                    float(row["field.angular_velocity.x"]),
                    float(row["field.angular_velocity.y"]),
                    float(row["field.angular_velocity.z"]),
                ],
                dtype=np.float64,
            )
            quat: FloatArray | None = None
            if "field.orientation.w" in row:
                q = np.array(
                    [
                        float(row["field.orientation.x"]),
                        float(row["field.orientation.y"]),
                        float(row["field.orientation.z"]),
                        float(row["field.orientation.w"]),
                    ],
                    dtype=np.float64,
                )
                nrm = float(np.linalg.norm(q))
                if nrm > 1e-6:
                    quat = q / nrm
            samples.append(
                ImuSample(unix_time_s=t_s, accel_mps2=acc, gyro_radps=gyro, quat_xyzw=quat)
            )
    samples.sort(key=lambda s: s.unix_time_s)
    return samples


def _gt_body_to_enu_quat(yaw_enu_forward_rad: float) -> FloatArray:
    """Return ``q_body_to_enu`` for X=Right, Y=Forward, Z=Up body frame.

    ``yaw_enu_forward_rad`` is the ENU heading of the vehicle forward (+Y) axis,
    so the body +X axis sits at ``yaw_enu_forward_rad - pi / 2``.
    """
    yaw_b2n = float(wrap_to_pi(yaw_enu_forward_rad - 0.5 * math.pi))
    return euler_rpy_to_quat_xyzw(0.0, 0.0, yaw_b2n)


def _compute_sat_geometry(
    obs_pr_m: float,
    t_rx_gps_s: float,
    eph: EphemerisRecord,
    ref_ecef_m: FloatArray,
    *,
    sat_frame: str = "tx",
) -> tuple[FloatArray, FloatArray, float, float, float, float, float]:
    """Return ``(sat_pos, sat_vel, clk_m, clk_drift_mps, el_rad, az_rad, tropo_m)``."""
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
    pos_out = pos_sagnac if sat_frame == "sagnac" else st.pos_ecef_m
    return (
        pos_out,
        st.vel_ecef_mps,
        C_LIGHT * st.clock_bias_s,
        C_LIGHT * st.clock_drift_sps,
        el_rad,
        az_rad,
        tropo_m,
    )


def export_m02_trace(
    *,
    epochs: list[GnssEpoch],
    ephem_records: list[EphemerisRecord],
    imu_samples: list[ImuSample],
    origin_ecef_m: FloatArray,
    out_csv: str | Path,
    lever_arm_body_m: FloatArray,
    sat_frame: str = "tx",
    min_el_deg: float = 10.0,
    init_mode: str = "spp",
    gt_init_enu: tuple[FloatArray, FloatArray, FloatArray] | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    """Write an M02 CSV trace file and return summary statistics."""
    if sat_frame not in ("tx", "sagnac"):
        raise ValueError(f"Unsupported sat_frame={sat_frame!r}; expected 'tx' or 'sagnac'.")
    if init_mode not in ("spp", "gt"):
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'spp' or 'gt'.")

    if max_epochs is not None:
        epochs = epochs[:max_epochs]
    if not epochs:
        raise ValueError("No GNSS epochs available to export.")

    spp_results = solve_spp_sequence(
        epochs, ephem_records, origin_ecef=origin_ecef_m, min_elevation_deg=min_el_deg
    )
    lat0, lon0, _ = ecef_to_lla(origin_ecef_m)
    r_en = rot_enu_to_ecef(lat0, lon0).T
    min_el_rad = math.radians(min_el_deg)

    # Determine epoch-0 INIT state.
    ep0 = epochs[0]
    spp0 = spp_results[0]
    if init_mode == "gt" and gt_init_enu is not None:
        init_pos, init_vel, init_quat = gt_init_enu
    else:
        init_pos = spp0.pos_enu_m if spp0.converged else np.zeros(3, dtype=np.float64)
        init_vel = (
            (r_en @ spp0.vel_ecef_mps)
            if (spp0.converged and spp0.vel_ecef_mps is not None)
            else np.zeros(3, dtype=np.float64)
        )
        first_quat = next((s.quat_xyzw for s in imu_samples if s.quat_xyzw is not None), None)
        if first_quat is not None:
            init_quat = first_quat
        elif gt_init_enu is not None:
            init_quat = gt_init_enu[2]
        else:
            init_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_obs_total = 0
    n_obs_active = 0
    n_obs_excluded = 0
    n_imu = 0
    last_ref_ecef = spp0.pos_ecef_m if spp0.converged else origin_ecef_m

    with out_path.open("w", encoding="utf-8", newline="") as fp:
        fp.write("# fgo_integrity M02 headless trace (Apache-2.0, clean-room)\n")
        fp.write(f"# sat_frame={sat_frame} min_el_deg={min_el_deg} init_mode={init_mode}\n")
        fp.write(f"ORIGIN,{origin_ecef_m[0]:.6f},{origin_ecef_m[1]:.6f},{origin_ecef_m[2]:.6f}\n")
        fp.write(
            f"LEVER,{lever_arm_body_m[0]:.6f},{lever_arm_body_m[1]:.6f},{lever_arm_body_m[2]:.6f}\n"
        )
        fp.write(f"SAT_FRAME,{sat_frame}\n")
        fp.write(
            f"INIT,{ep0.unix_time_s:.6f},"
            f"{init_pos[0]:.6f},{init_pos[1]:.6f},{init_pos[2]:.6f},"
            f"{init_vel[0]:.6f},{init_vel[1]:.6f},{init_vel[2]:.6f},"
            f"{init_quat[0]:.8f},{init_quat[1]:.8f},{init_quat[2]:.8f},{init_quat[3]:.8f}\n"
        )

        # Merge IMU and OBS chronologically for streaming readability.
        imu_idx = 0
        for epoch, spp in zip(epochs, spp_results, strict=True):
            while (
                imu_idx < len(imu_samples) and imu_samples[imu_idx].unix_time_s <= epoch.unix_time_s
            ):
                s = imu_samples[imu_idx]
                fp.write(
                    f"IMU,{s.unix_time_s:.6f},"
                    f"{s.accel_mps2[0]:.8f},{s.accel_mps2[1]:.8f},{s.accel_mps2[2]:.8f},"
                    f"{s.gyro_radps[0]:.8f},{s.gyro_radps[1]:.8f},{s.gyro_radps[2]:.8f}\n"
                )
                imu_idx += 1
                n_imu += 1

            ref_ecef = spp.pos_ecef_m if spp.converged else last_ref_ecef
            if spp.converged:
                last_ref_ecef = spp.pos_ecef_m

            t_rx = epoch.gps_time_s
            for obs in epoch.obs:
                eph = select_ephemeris(ephem_records, obs.sys, obs.prn, t_rx)
                if eph is None:
                    continue
                pos_s, vel_s, clk_m, clk_drift_mps, el_rad, az_rad, tropo_m = _compute_sat_geometry(
                    obs.pseudorange_m, t_rx, eph, ref_ecef, sat_frame=sat_frame
                )
                excluded = 1 if el_rad < min_el_rad else 0
                sigma_pr = float(
                    elevation_sigma_floor(np.array([max(el_rad, math.radians(5.0))]))[0]
                )
                sin_el = max(math.sin(max(el_rad, math.radians(5.0))), 0.17)
                sigma_rr = max(0.05, 0.05 / sin_el)
                rr_mps = (
                    -LAMBDA_L1_M * obs.doppler_hz if abs(obs.doppler_hz) > 1e-6 else float("nan")
                )
                rr_str = f"{rr_mps:.6f}" if math.isfinite(rr_mps) else ""

                fp.write(
                    f"OBS,{epoch.unix_time_s:.6f},{obs.sys},{obs.prn},{obs.signal},"
                    f"{obs.pseudorange_m:.6f},{rr_str},"
                    f"{pos_s[0]:.6f},{pos_s[1]:.6f},{pos_s[2]:.6f},"
                    f"{vel_s[0]:.6f},{vel_s[1]:.6f},{vel_s[2]:.6f},"
                    f"{clk_m:.6f},{clk_drift_mps:.6f},0.000000,{tropo_m:.6f},"
                    f"{sigma_pr:.6f},{sigma_rr:.6f},{obs.cn0_dbhz:.3f},"
                    f"{el_rad:.6f},{az_rad:.6f},{excluded}\n"
                )
                n_obs_total += 1
                if excluded:
                    n_obs_excluded += 1
                else:
                    n_obs_active += 1

    return {
        "out_csv": str(out_path),
        "num_epochs": len(epochs),
        "num_imu": n_imu,
        "num_obs_total": n_obs_total,
        "num_obs_active": n_obs_active,
        "num_obs_excluded": n_obs_excluded,
        "sat_frame": sat_frame,
        "init_mode": init_mode,
        "min_el_deg": min_el_deg,
        "origin_ecef_m": origin_ecef_m.tolist(),
        "lever_arm_body_m": lever_arm_body_m.tolist(),
        "init_pos_enu_m": init_pos.tolist(),
        "init_vel_enu_mps": init_vel.tolist(),
        "init_quat_xyzw": init_quat.tolist(),
        "t_start_s": epochs[0].unix_time_s,
        "t_end_s": epochs[-1].unix_time_s,
        "epoch0_spp_err_enu_m": ecef_to_enu(spp0.pos_ecef_m, origin_ecef_m).tolist()
        if spp0.converged
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export GNSS+IMU trace CSV for m02_headless_runner."
    )
    parser.add_argument("obs_or_mcap", type=Path, help="Input .mcap bag or RINEX 3.xx obs file.")
    parser.add_argument("nav", type=Path, help="RINEX 3.xx broadcast navigation file.")
    parser.add_argument("imu_csv", type=Path, help="ROS sensor_msgs/Imu CSV (e.g. Xsens MTi-10).")
    parser.add_argument("out_csv", type=Path, help="Output M02 trace CSV path.")
    parser.add_argument("--gt-txt", type=Path, default=None, help="NovAtel SPAN GT text file.")
    parser.add_argument(
        "--origin-ecef",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="WGS-84 ECEF origin [m] (overrides --gt-txt origin).",
    )
    parser.add_argument(
        "--lever-arm",
        type=float,
        nargs=3,
        default=(0.0, 0.86, -0.31),
        metavar=("LX", "LY", "LZ"),
        help="Body-frame antenna lever arm [m] (default: UrbanNav ANTENNA_T_IMU).",
    )
    parser.add_argument("--sat-frame", choices=("tx", "sagnac"), default="tx")
    parser.add_argument("--init-mode", choices=("spp", "gt"), default="spp")
    parser.add_argument("--min-el-deg", type=float, default=10.0)
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()

    if args.obs_or_mcap.suffix.lower() == ".mcap":
        epochs = [m.epoch for m in read_gnss_mcap(args.obs_or_mcap)]
    else:
        epochs = parse_rinex3_obs(args.obs_or_mcap)
    ephem = parse_rinex3_nav(args.nav)

    gt_init_enu: tuple[FloatArray, FloatArray, FloatArray] | None = None
    origin_ecef: FloatArray | None = (
        None if args.origin_ecef is None else np.asarray(args.origin_ecef, dtype=np.float64)
    )
    if args.gt_txt is not None:
        gt = parse_novatel_span_txt(args.gt_txt)
        if origin_ecef is None:
            origin_ecef = gt.origin_ecef_m
        idx0 = int(np.argmin(np.abs(gt.timestamps_s - epochs[0].unix_time_s)))
        vel0 = np.zeros(3, dtype=np.float64)
        if idx0 + 1 < gt.timestamps_s.size:
            dt = float(gt.timestamps_s[idx0 + 1] - gt.timestamps_s[idx0])
            if dt > 1e-6:
                vel0 = (gt.pos_enu_m[idx0 + 1] - gt.pos_enu_m[idx0]) / dt
        gt_init_enu = (
            gt.pos_enu_m[idx0].copy(),
            vel0,
            _gt_body_to_enu_quat(float(gt.yaw_enu_rad[idx0])),
        )
    if origin_ecef is None:
        spp_first = solve_spp_sequence(epochs[:1], ephem, min_elevation_deg=args.min_el_deg)[0]
        if not spp_first.converged:
            raise ValueError("Cannot infer ENU origin; pass --origin-ecef or --gt-txt.")
        origin_ecef = spp_first.pos_ecef_m

    imu_samples = load_ros_imu_csv(
        args.imu_csv,
        t_min_s=epochs[0].unix_time_s - 0.1,
        t_max_s=epochs[-1].unix_time_s + 0.1,
    )
    summary = export_m02_trace(
        epochs=epochs,
        ephem_records=ephem,
        imu_samples=imu_samples,
        origin_ecef_m=origin_ecef,
        out_csv=args.out_csv,
        lever_arm_body_m=np.asarray(args.lever_arm, dtype=np.float64),
        sat_frame=args.sat_frame,
        min_el_deg=args.min_el_deg,
        init_mode=args.init_mode,
        gt_init_enu=gt_init_enu,
        max_epochs=args.max_epochs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
