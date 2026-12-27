#!/usr/bin/env python3
"""Convert UrbanNav-TK (Tokyo Odaiba/Shinjuku) RINEX + Applanix GT to 1 Hz M02 trace.

Subsamples the 5 Hz u-blox F9P RINEX stream to 1 Hz to match ``m02_headless_runner``.
Because Tokyo sensor extrinsics/lever arms are undocumented in UrbanNavDataset,
exported traces are intended for zero-shot GNSS-only (``--use-imu 0``) evaluation.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import ecef_to_enu, ecef_to_lla, sat_el_az
from fgo_integrity.rinex import (
    LAMBDA_L1_M,
    compute_sat_state,
    parse_rinex3_nav,
    parse_rinex3_obs,
    saastamoinen_tropo_m,
    select_ephemeris,
)

GPS_EPOCH_UNIX_S = 315964800.0
SECONDS_PER_WEEK = 604800.0
LEAP_S = 18.0


def _load_applanix_ref(ref_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(unix_t, ecef_xyz, origin_ecef)`` sorted by time."""
    ts: list[float] = []
    xyz: list[list[float]] = []
    with ref_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row = {k.strip(): v.strip() for k, v in raw.items() if k is not None and v is not None}
            tow = float(row["GPS TOW (s)"])
            week = int(float(row["GPS Week"]))
            t_unix = GPS_EPOCH_UNIX_S + week * SECONDS_PER_WEEK + tow - LEAP_S
            ts.append(t_unix)
            xyz.append(
                [float(row["ECEF X (m)"]), float(row["ECEF Y (m)"]), float(row["ECEF Z (m)"])]
            )
    t_arr = np.asarray(ts, dtype=np.float64)
    p_arr = np.asarray(xyz, dtype=np.float64)
    return t_arr, p_arr, p_arr[0].copy()


def export_tokyo_1hz(raw_dir: Path, out_dir: Path, *, min_el_deg: float = 10.0) -> dict[str, int]:
    obs_epochs = parse_rinex3_obs(raw_dir / "rover_ublox.obs")
    ephs = parse_rinex3_nav(raw_dir / "base.nav")
    ref_t, ref_ecef, origin_ecef = _load_applanix_ref(raw_dir / "reference.csv")
    _, _, origin_alt = ecef_to_lla(origin_ecef)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "m02_trace.csv"
    gt_tum_path = out_dir / "gt_enu.tum"

    trace_lines = [
        "# UrbanNav-TK zero-shot 1 Hz GNSS trace (Apache-2.0, clean-room)",
        f"ORIGIN,{origin_ecef[0]:.6f},{origin_ecef[1]:.6f},{origin_ecef[2]:.6f}",
        "LEVER,0.000000,0.000000,0.000000",
        "SAT_FRAME,tx",
    ]
    gt_lines = ["# timestamp_s tx_enu_m ty_enu_m tz_enu_m qx qy qz qw"]

    last_sec = -1
    n_exported = 0
    for ep in obs_epochs:
        sec_bin = math.floor(ep.unix_time_s + 0.05)
        if sec_bin == last_sec:
            continue
        # Match nearest Applanix GT sample within 0.25 s.
        idx = int(np.searchsorted(ref_t, ep.unix_time_s))
        best_i, best_dt = -1, 1.0
        for cand in (idx - 1, idx):
            if 0 <= cand < ref_t.size:
                dt = abs(float(ref_t[cand]) - ep.unix_time_s)
                if dt < best_dt:
                    best_dt = dt
                    best_i = cand
        if best_i < 0 or best_dt > 0.25:
            continue

        obs_rows: list[str] = []
        for o in ep.obs:
            if not math.isfinite(o.pseudorange_m) or o.pseudorange_m < 1e6:
                continue
            eph = select_ephemeris(ephs, o.sys, o.prn, ep.gps_time_s)
            if eph is None:
                continue
            st = compute_sat_state(eph, ep.gps_time_s - o.pseudorange_m / 299792458.0)
            el, az = sat_el_az(st.pos_ecef_m, origin_ecef)
            if math.degrees(el) < min_el_deg:
                continue
            tropo = saastamoinen_tropo_m(el, origin_alt)
            rr = -LAMBDA_L1_M * o.doppler_hz if math.isfinite(o.doppler_hz) else 0.0
            sig_pr = max(float(elevation_sigma_floor(el)), 1.5)
            sat_clk_m = st.clock_bias_s * 299792458.0
            sat_drift = st.clock_drift_sps * 299792458.0
            obs_rows.append(
                f"OBS,{ep.unix_time_s:.6f},{o.sys},{o.prn},0,{o.pseudorange_m:.6f},{rr:.6f},"
                f"{st.pos_ecef_m[0]:.6f},{st.pos_ecef_m[1]:.6f},{st.pos_ecef_m[2]:.6f},"
                f"{st.vel_ecef_mps[0]:.6f},{st.vel_ecef_mps[1]:.6f},{st.vel_ecef_mps[2]:.6f},"
                f"{sat_clk_m:.6f},{sat_drift:.6f},0.000000,{tropo:.6f},"
                f"{sig_pr:.6f},0.250000,{o.cn0_dbhz:.3f},{el:.6f},{az:.6f},0"
            )
        if len(obs_rows) < 4:
            continue

        last_sec = sec_bin
        gt_enu = ecef_to_enu(ref_ecef[best_i], origin_ecef)
        trace_lines.append(f"INIT,{ep.unix_time_s:.6f},0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0")
        trace_lines.extend(obs_rows)
        gt_lines.append(
            f"{ep.unix_time_s:.6f} {gt_enu[0]:.6f} {gt_enu[1]:.6f} {gt_enu[2]:.6f} 0 0 0 1"
        )
        n_exported += 1

    trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    gt_tum_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    return {"n_obs_epochs_raw": len(obs_epochs), "n_epochs_exported": n_exported}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UrbanNav-TK 1 Hz GNSS trace.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-el-deg", type=float, default=10.0)
    args = parser.parse_args()
    stats = export_tokyo_1hz(args.raw_dir, args.out_dir, min_el_deg=args.min_el_deg)
    print(f"Exported {args.out_dir}: {stats}")


if __name__ == "__main__":
    main()
