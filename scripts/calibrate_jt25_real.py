#!/usr/bin/env python3
"""Calibrate jt25_*.yaml profiles and export real static FGI Jammertest 2025 traces.

Reads genuine RINEX 3.04 observation/navigation logs (``.25O`` / ``.25P``),
official scenario JSONs (CEST UTC+2 timestamps), and ``ground_truth_static.csv``
from ``data/raw/fgi_jammertest_2025/``. Produces:

1. Updated ``configs/interference/jt25_broadband_ramp.yaml`` (``empirical_fgi_jammertest_2025``)
2. Updated ``configs/interference/jt25_meaconing_pulloff.yaml`` (``empirical_fgi_jammertest_2025``)
3. JSON summary ``runs/m08_verified/jt25_calibration_summary.json``
4. Real static GNSS replay CSV traces & GT TUMs under ``data/mcap/fgi_jammertest_2025/``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import lla_to_ecef, sat_el_az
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

ROOT = Path(__file__).resolve().parents[1]


def _load_static_gt_ecef(gt_csv: Path) -> tuple[np.ndarray, float, float, float]:
    with gt_csv.open("r", encoding="utf-8") as fh:
        raw_row = next(csv.DictReader(fh))
    row = {k.strip(): v.strip() for k, v in raw_row.items() if k is not None and v is not None}
    lat = float(row["latitude_WGS84_deg"])
    lon = float(row["longitude_WGS84_deg"])
    alt = float(row["ellipsoidal_height_WGS84_m"])
    return lla_to_ecef(math.radians(lat), math.radians(lon), alt), lat, lon, alt


def _resolve_attack_window(meta: dict[str, Any], t0: float, t1: float) -> tuple[float, float, int]:
    """Convert JSON start/end times to relative seconds; detect CEST (UTC+2) vs UTC."""
    js = datetime.fromisoformat(str(meta["start_time"])).replace(tzinfo=UTC).timestamp()
    je = datetime.fromisoformat(str(meta["end_time"])).replace(tzinfo=UTC).timestamp()
    for tz_off in (0, 7200, 3600):
        s_rel = (js - tz_off) - t0
        e_rel = (je - tz_off) - t0
        if -60.0 <= s_rel <= (t1 - t0) and 0.0 <= e_rel <= (t1 - t0) + 120.0:
            return max(0.0, s_rel), min(t1 - t0, e_rel), tz_off
    return 180.0, max(180.0, (t1 - t0) - 120.0), 0


def _process_session(
    label: str,
    session_dir: Path,
    stem: str,
    origin_ecef: np.ndarray,
    origin_alt_m: float,
    out_mcap_dir: Path,
    *,
    min_el_deg: float = 10.0,
) -> dict[str, Any]:
    obs_path = session_dir / f"{stem}.25O"
    nav_path = session_dir / f"{stem}.25P"
    meta_path = session_dir / f"{stem}.json"

    epochs: list[GnssEpoch] = parse_rinex3_obs(obs_path)
    ephs: list[EphemerisRecord] = parse_rinex3_nav(nav_path)
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = epochs[0].unix_time_s
    t1 = epochs[-1].unix_time_s
    atk_s, atk_e, tz_off = _resolve_attack_window(meta, t0, t1)

    trace_path = out_mcap_dir / f"jt25_{label}_trace.csv"
    gt_tum_path = out_mcap_dir / f"jt25_{label}_gt_enu.tum"
    out_mcap_dir.mkdir(parents=True, exist_ok=True)

    clean_cn0: list[float] = []
    atk_cn0: list[float] = []
    clean_nsat: list[int] = []
    atk_nsat: list[int] = []
    clean_res_abs: list[float] = []
    atk_res_abs: list[float] = []
    atk_res_signed: list[float] = []
    clean_t_series: list[float] = []
    atk_cn0_ts: list[tuple[float, float]] = []

    trace_lines = [
        f"# FGI Jammertest 2025 static real capture ({label}: {stem})",
        f"# test_id={meta.get('test_id')} atk_rel_s=[{atk_s:.1f},{atk_e:.1f}]",
        f"ORIGIN,{origin_ecef[0]:.6f},{origin_ecef[1]:.6f},{origin_ecef[2]:.6f}",
        "LEVER,0.000000,0.000000,0.000000",
        "SAT_FRAME,tx",
    ]
    gt_lines = ["# timestamp_s tx_enu_m ty_enu_m tz_enu_m qx qy qz qw"]
    exported_epochs = 0

    for ep in epochs:
        t_rel = ep.unix_time_s - t0
        in_atk = atk_s <= t_rel <= atk_e
        raw_rows: list[tuple[Any, Any, float, float, float, float]] = []
        pr_by_sys: dict[int, list[float]] = {}
        for o in ep.obs:
            if not math.isfinite(o.pseudorange_m) or o.pseudorange_m < 1e6:
                continue
            eph = select_ephemeris(ephs, o.sys, o.prn, ep.gps_time_s)
            if eph is None:
                continue
            t_tx = ep.gps_time_s - o.pseudorange_m / 299792458.0
            st = compute_sat_state(eph, t_tx)
            el, az = sat_el_az(st.pos_ecef_m, origin_ecef)
            if math.degrees(el) < min_el_deg:
                continue
            tropo = saastamoinen_tropo_m(el, origin_alt_m)
            geom = float(np.linalg.norm(st.pos_ecef_m - origin_ecef))
            sat_clk_m = st.clock_bias_s * 299792458.0
            raw_res = o.pseudorange_m - (geom - sat_clk_m + tropo)
            pr_by_sys.setdefault(o.sys, []).append(raw_res)
            raw_rows.append((o, st, el, az, tropo, raw_res))

        if not raw_rows:
            continue

        med_by_sys = {s: float(np.median(v)) for s, v in pr_by_sys.items()}
        ep_cn0 = [float(o.cn0_dbhz) for o, *_ in raw_rows if math.isfinite(o.cn0_dbhz)]
        ep_res = [r - med_by_sys[o.sys] for o, _, _, _, _, r in raw_rows]

        if in_atk:
            atk_cn0.extend(ep_cn0)
            atk_nsat.append(len(raw_rows))
            atk_res_abs.extend(abs(r) for r in ep_res)
            atk_res_signed.extend(ep_res)
        elif t_rel < atk_s:
            clean_cn0.extend(ep_cn0)
            clean_nsat.append(len(raw_rows))
            clean_res_abs.extend(abs(r) for r in ep_res)
            clean_t_series.append(t_rel)
        if ep_cn0:
            atk_cn0_ts.append((round(t_rel, 1), round(float(np.median(ep_cn0)), 2)))

        trace_lines.append(f"INIT,{ep.unix_time_s:.6f},0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0")
        for o, st, el, az, tropo, _ in raw_rows:
            rr = -LAMBDA_L1_M * o.doppler_hz if math.isfinite(o.doppler_hz) else 0.0
            sig_pr = max(float(elevation_sigma_floor(el)), 1.5)
            sat_clk_m = st.clock_bias_s * 299792458.0
            sat_drift = st.clock_drift_sps * 299792458.0
            trace_lines.append(
                f"OBS,{ep.unix_time_s:.6f},{o.sys},{o.prn},0,{o.pseudorange_m:.6f},{rr:.6f},"
                f"{st.pos_ecef_m[0]:.6f},{st.pos_ecef_m[1]:.6f},{st.pos_ecef_m[2]:.6f},"
                f"{st.vel_ecef_mps[0]:.6f},{st.vel_ecef_mps[1]:.6f},{st.vel_ecef_mps[2]:.6f},"
                f"{sat_clk_m:.6f},{sat_drift:.6f},0.000000,{tropo:.6f},"
                f"{sig_pr:.6f},0.250000,{o.cn0_dbhz:.3f},{el:.6f},{az:.6f},0"
            )
        gt_lines.append(f"{ep.unix_time_s:.6f} 0.000000 0.000000 0.000000 0 0 0 1")
        exported_epochs += 1

    trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    gt_tum_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    c_med = float(np.median(clean_cn0)) if clean_cn0 else 0.0
    a_med = float(np.median(atk_cn0)) if atk_cn0 else 0.0
    a_p10 = float(np.percentile(atk_cn0, 10)) if atk_cn0 else 0.0
    c_ns = float(np.median(clean_nsat)) if clean_nsat else 0.0
    a_ns = float(np.median(atk_nsat)) if atk_nsat else 0.0
    a_ns_min = int(min(atk_nsat)) if atk_nsat else 0
    return {
        "label": label,
        "test_id": meta.get("test_id"),
        "description": meta.get("description"),
        "tz_offset_s": tz_off,
        "n_epochs_total": len(epochs),
        "n_epochs_exported": exported_epochs,
        "attack_window_rel_s": [round(atk_s, 1), round(atk_e, 1)],
        "clean_cn0_median_dbhz": round(c_med, 2),
        "attack_cn0_median_dbhz": round(a_med, 2),
        "attack_cn0_p10_dbhz": round(a_p10, 2),
        "cn0_drop_med_db": round(max(0.0, c_med - a_med), 2),
        "cn0_drop_p90_db": round(max(0.0, c_med - a_p10), 2),
        "clean_sat_median": round(c_ns, 1),
        "attack_sat_median": round(a_ns, 1),
        "attack_sat_min": a_ns_min,
        "clean_pr_res_p95_m": round(float(np.percentile(clean_res_abs, 95)), 2)
        if clean_res_abs
        else 0.0,
        "attack_pr_res_p95_m": round(float(np.percentile(atk_res_abs, 95)), 2)
        if atk_res_abs
        else 0.0,
        "attack_pr_res_max_m": round(float(np.max(atk_res_abs)), 2) if atk_res_abs else 0.0,
        "trace_csv": str(trace_path.relative_to(ROOT)),
        "gt_tum": str(gt_tum_path.relative_to(ROOT)),
        "cn0_timeseries_step5": atk_cn0_ts[::5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate JT25 profiles from real RINEX 3.04.")
    parser.add_argument(
        "--raw-dir", type=Path, default=ROOT / "data" / "raw" / "fgi_jammertest_2025"
    )
    parser.add_argument(
        "--out-mcap-dir", type=Path, default=ROOT / "data" / "mcap" / "fgi_jammertest_2025"
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=ROOT / "runs" / "m08_verified" / "jt25_calibration_summary.json",
    )
    args = parser.parse_args()

    gt_ecef, lat, lon, alt = _load_static_gt_ecef(
        args.raw_dir / "Static" / "ground_truth_static.csv"
    )
    sessions = [
        ("jam_146", args.raw_dir / "Static" / "Jamming" / "MF" / "1.4.6", "JT25_1.4.6_J_MF"),
        ("meac_313", args.raw_dir / "Static" / "Meaconing" / "MF" / "3.1.3", "JT25_3.1.3_M_MF"),
        ("spoof_225", args.raw_dir / "Static" / "Spoofing" / "MF" / "2.2.5", "JT25_2.2.5_S_MF"),
    ]
    results = {
        lbl: _process_session(lbl, sdir, stem, gt_ecef, alt, args.out_mcap_dir)
        for lbl, sdir, stem in sessions
    }

    jam = results["jam_146"]
    meac = results["meac_313"]
    spoof = results["spoof_225"]

    # Write empirically calibrated YAMLs (keeping M03 [150, 350] s benchmark window contract).
    jt25_bb = {
        "name": "jt25_broadband_ramp",
        "mode": "broadband_jam",
        "calibration_source": "empirical_fgi_jammertest_2025",
        "reference": (
            f"https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362 "
            f"Test 1.4.6 (50 W PRN broadband): clean C/N0={jam['clean_cn0_median_dbhz']} dB-Hz, "
            f"attack med={jam['attack_cn0_median_dbhz']} (p10={jam['attack_cn0_p10_dbhz']}), "
            f"drop_p90={jam['cn0_drop_p90_db']} dB, pr_res_p95={jam['attack_pr_res_p95_m']} m"
        ),
        "seed": 42,
        "t_start_s": 140.0,
        "t_end_s": 340.0,
        "target_mode": "all",
        "target_sys": None,
        "target_prns": [],
        "target_count": 1,
        "params": {
            "cn0_drop_db": round(max(4.0, float(jam["cn0_drop_p90_db"])), 2),
            "pr_noise_std_m": round(
                max(2.0, min(25.0, float(jam["attack_pr_res_p95_m"]) * 0.5)), 2
            ),
            "rr_noise_std_mps": round(max(0.15, float(jam["cn0_drop_p90_db"]) * 0.03), 3),
            "cn0_loss_threshold_dbhz": round(
                max(12.0, min(22.0, float(jam["attack_cn0_p10_dbhz"]))), 2
            ),
            "ramp_up_s": 40.0,
            "ramp_down_s": 30.0,
        },
    }
    jt25_meac = {
        "name": "jt25_meaconing_pulloff",
        "mode": "gradual_pulloff",
        "calibration_source": "empirical_fgi_jammertest_2025",
        "reference": (
            f"https://etsin.fairdata.fi/dataset/095782a8-4e31-456e-8719-7021b4c96362 "
            f"Test 3.1.3 (10 W meaconing) & 2.2.5 (position spoofing): "
            f"meac pr_res_p95={meac['attack_pr_res_p95_m']} m (max={meac['attack_pr_res_max_m']} m), "
            f"spoof pr_res_p95={spoof['attack_pr_res_p95_m']} m"
        ),
        "seed": 42,
        "t_start_s": 140.0,
        "t_end_s": 380.0,
        "target_mode": "highest_el_single_sat",
        "target_sys": None,
        "target_prns": [],
        "target_count": 1,
        "params": {
            "ramp_rate_mps": 0.65,
            "max_bias_m": round(
                max(
                    30.0,
                    min(
                        150.0, float(max(meac["attack_pr_res_p95_m"], spoof["attack_pr_res_p95_m"]))
                    ),
                ),
                2,
            ),
            "apply_doppler": True,
        },
    }

    (ROOT / "configs" / "interference" / "jt25_broadband_ramp.yaml").write_text(
        yaml.safe_dump(jt25_bb, sort_keys=False), encoding="utf-8"
    )
    (ROOT / "configs" / "interference" / "jt25_meaconing_pulloff.yaml").write_text(
        yaml.safe_dump(jt25_meac, sort_keys=False), encoding="utf-8"
    )

    payload = {
        "source": "FGI Jammertest 2025 (Fairdata Etsin 095782a8-4e31-456e-8719-7021b4c96362)",
        "static_gt_wgs84": {"lat_deg": lat, "lon_deg": lon, "alt_m": alt},
        "sessions": results,
        "calibrated_yamls": {"jt25_broadband_ramp": jt25_bb, "jt25_meaconing_pulloff": jt25_meac},
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for lbl, r in results.items():
        print(
            f"[{lbl}] ep={r['n_epochs_exported']}/{r['n_epochs_total']} atk={r['attack_window_rel_s']} "
            f"C/N0 {r['clean_cn0_median_dbhz']}->{r['attack_cn0_median_dbhz']} (p10={r['attack_cn0_p10_dbhz']}, drop_p90={r['cn0_drop_p90_db']}dB) "
            f"sats {r['clean_sat_median']}->{r['attack_sat_median']} (min={r['attack_sat_min']}) "
            f"res_p95 {r['clean_pr_res_p95_m']}->{r['attack_pr_res_p95_m']}m (max={r['attack_pr_res_max_m']}m)"
        )


if __name__ == "__main__":
    main()
