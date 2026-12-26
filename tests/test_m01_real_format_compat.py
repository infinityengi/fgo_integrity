"""Regression tests for real-world UrbanNav-HK / RINEX 3.04 format compatibility.

All fixtures are tiny anonymized/synthetic snippets mirroring real format edge
cases observed in UrbanNav-HK-Medium-Urban-1 and BRDM00DLR RINEX 3.04 files
(zero raw dataset bytes committed, Invariant I6).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from fgo_integrity.geodesy import ecef_to_lla, lla_to_ecef, sagnac_rotate, sat_el_az
from fgo_integrity.mcap_io import _parse_dms_deg, parse_novatel_span_txt
from fgo_integrity.rinex import (
    SYS_GAL,
    SYS_GPS,
    EphemerisRecord,
    GnssEpoch,
    RawSatObs,
    compute_sat_state,
    detect_clock_jumps,
    parse_rinex3_nav,
    parse_rinex3_obs,
)
from fgo_integrity.spp import solve_spp_epoch


def test_parse_dms_deg_preserves_negative_zero() -> None:
    assert np.isclose(_parse_dms_deg("-0", "15", "36.0"), -0.26, atol=1e-12)
    assert np.isclose(_parse_dms_deg("0", "15", "36.0"), 0.26, atol=1e-12)
    assert np.isclose(_parse_dms_deg("-12", "30", "0.0"), -12.5, atol=1e-12)
    assert np.isclose(_parse_dms_deg("22", "18", "04.32"), 22.0 + 18.0 / 60.0 + 4.32 / 3600.0)


def test_parse_novatel_ie_dms_format_with_crlf(tmp_path: Path) -> None:
    """Real UrbanNav SPAN-CPT exports use 20-column IE DMS format with CRLF."""
    lat0, lon0, alt0 = 22.3, 114.18, 3.5
    p0 = lla_to_ecef(math.radians(lat0), math.radians(lon0), alt0)
    # Drive East (ENU yaw = 0 deg -> NovAtel CW-from-North heading = 90 deg) at 5 m/s.
    lines = [
        "      UTCTime       Week   GPSTime         Latitude        Longitude"
        "        H-Ell VelBdyX VelBdyY VelBdyZ AccBdyX AccBdyY AccBdyZ"
        "           Roll          Pitch        Heading Q",
        "        (sec)    (weeks)     (sec)       (+/-D M S)       (+/-D M S)"
        "          (m)   (m/s)   (m/s)   (m/s) (m/s^2) (m/s^2) (m/s^2)"
        "          (deg)          (deg)          (deg)  ",
    ]
    for k in range(6):
        # 5 m East per second at lat=22.3 deg
        dlon_deg = (5.0 * k) / (111320.0 * math.cos(math.radians(lat0)))
        lon = lon0 + dlon_deg
        lat_d = int(lat0)
        lat_m = int((lat0 - lat_d) * 60.0)
        lat_s = ((lat0 - lat_d) * 60.0 - lat_m) * 60.0
        lon_d = int(lon)
        lon_m = int((lon - lon_d) * 60.0)
        lon_s = ((lon - lon_d) * 60.0 - lon_m) * 60.0
        lines.append(
            f"{1700000000.0 + k:13.2f} 2288.00000 {345618.0 + k:9.2f} "
            f"{lat_d:4d} {lat_m:2d} {lat_s:8.5f} {lon_d:4d} {lon_m:2d} {lon_s:8.5f} "
            f"{alt0:12.3f}   0.000   5.000   0.000   0.000   0.000   0.000 "
            f"  0.1000000000   0.2000000000  90.0000000000 2"
        )
    gt_path = tmp_path / "span_ie_dms.txt"
    gt_path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))

    gt = parse_novatel_span_txt(gt_path)
    assert gt.timestamps_s.size == 6
    assert np.linalg.norm(gt.origin_ecef_m - p0) < 0.05
    assert gt.yaw_check.passed
    assert gt.yaw_check.p95_abs_error_deg < 0.5
    assert np.allclose(gt.yaw_enu_rad, 0.0, atol=1e-6)


def test_rinex304_nav_galileo_inav_vs_fnav_bgd_and_skipping(tmp_path: Path) -> None:
    """Verify I/NAV uses BGD E5b/E1 (b6[3]) while F/NAV falls back to BGD E5a/E1 (b6[2])."""
    nav_text = "\n".join(
        [
            "     3.04           NAVIGATION DATA     M                   RINEX VERSION / TYPE",
            "                                                            END OF HEADER       ",
            "R01 2021 05 17 00 00 00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "S28 2021 05 17 00 00 00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "E01 2021 05 17 00 00 00 1.000000000000e-04 0.000000000000e+00 0.000000000000e+00",
            "     1.600000000000e+01 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 1.000000000000e-04 0.000000000000e+00 5.440600000000e+03",
            "     8.640000000000e+04 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     9.780000000000e-01 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 5.170000000000e+02 2.158000000000e+03                   ",
            "     3.120000000000e+00 0.000000000000e+00 1.110000000000e-10 4.440000000000e-10",
            "     8.700000000000e+04                                                         ",
            "E02 2021 05 17 00 00 00 1.000000000000e-04 0.000000000000e+00 0.000000000000e+00",
            "     1.600000000000e+01 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 1.000000000000e-04 0.000000000000e+00 5.440600000000e+03",
            "     8.640000000000e+04 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     9.780000000000e-01 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00",
            "     0.000000000000e+00 2.580000000000e+02 2.158000000000e+03                   ",
            "     3.120000000000e+00 0.000000000000e+00 2.220000000000e-10 0.000000000000e+00",
            "     8.700000000000e+04                                                         ",
        ]
    )
    nav_path = tmp_path / "brdm_sample.rnx"
    nav_path.write_text(nav_text + "\n", encoding="utf-8")

    recs = parse_rinex3_nav(nav_path)
    assert len(recs) == 2
    by_prn = {r.prn: r for r in recs}
    assert by_prn[1].sys == SYS_GAL
    assert np.isclose(by_prn[1].tgd, 4.44e-10)
    assert np.isclose(by_prn[2].tgd, 2.22e-10)


def test_rinex303_crlf_sparse_obs_and_4ms_clock_jump(tmp_path: Path) -> None:
    """Mirror UrbanNav RTKCONV 3.03 CRLF obs with missing phase and +-4 ms clock steps."""
    obs_lines = [
        "     3.03           OBSERVATION DATA    M: Mixed            RINEX VERSION / TYPE",
        "G    4 C1C L1C D1C S1C                                      SYS / # / OBS TYPES ",
        "  2021     5    17     2    33   13.0000000     GPS         TIME OF FIRST OBS   ",
        "                                                            END OF HEADER       ",
        "> 2021  5 17  2 33 13.0000000  0  3",
        "G 1  23000000.000 8                      2500.000          27.000",
        "G 8  22500000.000 8                     -2400.000          27.000",
        "G21  22000000.000 9                       320.000          24.000",
        "> 2021  5 17  2 33 14.0000000  0  3",
        "G 1  21801000.000 8                      2500.000          27.000",
        "G 8  21301000.000 8                     -2400.000          27.000",
        "G21  20801000.000 9                       320.000          24.000",
    ]
    obs_path = tmp_path / "rtkconv_sample.obs"
    obs_path.write_bytes(("\r\n".join(obs_lines) + "\r\n").encode("utf-8"))

    epochs = parse_rinex3_obs(obs_path)
    assert len(epochs) == 2
    assert len(epochs[0].obs) == 3
    jumps = detect_clock_jumps(epochs)
    assert len(jumps) == 1
    assert jumps[0].epoch_index == 1
    assert abs(jumps[0].median_delta_pr_m + 1_199_000.0) < 1.0


def test_spp_handles_constellation_dropped_by_elevation_mask() -> None:
    """When elevation mask removes the lone Galileo sat, SPP solves GPS-only cleanly."""
    rx_true = lla_to_ecef(math.radians(22.3), math.radians(114.18), 10.0)
    week = 2158
    t_rx = week * 604800.0 + 95600.0
    ephems: list[EphemerisRecord] = []
    obs_list: list[RawSatObs] = []

    def make_eph(sys_id: int, prn: int, omega0: float, m0: float) -> EphemerisRecord:
        return EphemerisRecord(
            sys=sys_id,
            prn=prn,
            toc_gps_s=t_rx,
            toe_gps_s=t_rx,
            week=week,
            af0=0.0,
            af1=0.0,
            af2=0.0,
            crs=0.0,
            delta_n=0.0,
            m0=m0,
            cuc=0.0,
            ecc=0.001,
            cus=0.0,
            sqrt_a=5153.6,
            cic=0.0,
            omega0=omega0,
            cis=0.0,
            i0=0.96,
            crc=0.0,
            omega=0.0,
            omega_dot=0.0,
            idot=0.0,
        )

    def _exact_pr(e: EphemerisRecord) -> tuple[float, float]:
        tau = 0.075
        p_s = np.zeros(3, dtype=np.float64)
        for _ in range(3):
            st = compute_sat_state(e, t_rx - tau)
            p_s = sagnac_rotate(st.pos_ecef_m, tau)
            tau = float(np.linalg.norm(p_s - rx_true)) / 299792458.0
        el, _ = sat_el_az(p_s, rx_true)
        return float(np.linalg.norm(p_s - rx_true)), el

    # Pick 5 well-spread high-elevation GPS sats + 1 low-elevation (2..8 deg) Galileo sat.
    gps_targets = [
        (0.0, 0.0),
        (1.3, 0.8),
        (2.6, 1.6),
        (3.9, 2.4),
        (5.2, 3.2),
    ]
    gps_candidates: list[tuple[EphemerisRecord, float, float, float]] = []
    for omega0 in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        for m0 in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            e = make_eph(SYS_GPS, 1, float(omega0), float(m0))
            pr, el = _exact_pr(e)
            if math.degrees(el) > 15.0:
                gps_candidates.append((e, pr, float(omega0), float(m0)))
    for prn, (to, tm) in enumerate(gps_targets, start=1):
        best = min(
            gps_candidates,
            key=lambda item: (item[2] - to) ** 2 + (item[3] - tm) ** 2,
        )
        e_base = best[0]
        e = make_eph(SYS_GPS, prn, e_base.omega0, e_base.m0)
        ephems.append(e)
        obs_list.append(RawSatObs(SYS_GPS, prn, 0, best[1], 0.0, 42.0))

    gal_added = False
    for omega0 in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
        for m0 in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
            e = make_eph(SYS_GAL, 11, float(omega0), float(m0))
            pr, el = _exact_pr(e)
            if 2.0 < math.degrees(el) < 8.0:
                ephems.append(e)
                obs_list.append(RawSatObs(SYS_GAL, 11, 0, pr, 0.0, 30.0))
                gal_added = True
                break
        if gal_added:
            break

    assert len(obs_list) == 6
    assert gal_added
    epoch = GnssEpoch(
        unix_time_s=1621218782.0, gps_week=week, gps_tow_s=95600.0, obs=tuple(obs_list)
    )
    res = solve_spp_epoch(epoch, ephems, init_ecef=rx_true + 10.0, apply_tropo=False)
    assert res.converged
    assert set(res.clock_bias_m.keys()) == {SYS_GPS}
    assert res.num_sats_used == 5
    lat, lon, alt = ecef_to_lla(res.pos_ecef_m)
    assert np.isfinite(lat)
    assert np.isfinite(lon)
    assert np.isfinite(alt)
    assert res.residual_rms_m < 1e-2
    assert np.linalg.norm(res.pos_ecef_m - rx_true) < 2.0


def test_export_m02_trace_schema_and_body_yaw(tmp_path: Path) -> None:
    """Verify M02 CSV exporter emits exact 23-column OBS rows and X=Right/Y=Fwd quat."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_m02_trace", Path(__file__).resolve().parents[1] / "scripts" / "export_m02_trace.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Driving East (yaw_enu_forward = 0) with X=Right, Y=Forward, Z=Up => yaw_b2n = -pi/2
    q_east = mod._gt_body_to_enu_quat(0.0)
    assert np.allclose(q_east, [0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)], atol=1e-9)

    rx_true = lla_to_ecef(math.radians(22.3), math.radians(114.18), 10.0)
    week = 2158
    t_rx = week * 604800.0 + 95600.0
    ephems: list[EphemerisRecord] = []
    obs_list: list[RawSatObs] = []
    for prn, (omega0, m0) in enumerate(
        [(0.2, 0.4), (1.4, 1.0), (2.5, 1.8), (3.8, 2.5), (5.0, 3.2)], start=1
    ):
        e = EphemerisRecord(
            sys=SYS_GPS,
            prn=prn,
            toc_gps_s=t_rx,
            toe_gps_s=t_rx,
            week=week,
            af0=0.0,
            af1=0.0,
            af2=0.0,
            crs=0.0,
            delta_n=0.0,
            m0=m0,
            cuc=0.0,
            ecc=0.001,
            cus=0.0,
            sqrt_a=5153.6,
            cic=0.0,
            omega0=omega0,
            cis=0.0,
            i0=0.96,
            crc=0.0,
            omega=0.0,
            omega_dot=0.0,
            idot=0.0,
        )
        st = compute_sat_state(e, t_rx - 0.075)
        p_s = sagnac_rotate(st.pos_ecef_m, 0.075)
        pr = float(np.linalg.norm(p_s - rx_true))
        ephems.append(e)
        obs_list.append(RawSatObs(SYS_GPS, prn, 0, pr, 120.0, 40.0))

    out_csv = tmp_path / "trace.csv"
    epoch = GnssEpoch(
        unix_time_s=1621218782.0, gps_week=week, gps_tow_s=95600.0, obs=tuple(obs_list)
    )
    summary = mod.export_m02_trace(
        epochs=[epoch],
        ephem_records=ephems,
        imu_samples=[],
        origin_ecef_m=rx_true,
        out_csv=out_csv,
        lever_arm_body_m=np.array([0.0, 0.86, -0.31]),
        sat_frame="tx",
        min_el_deg=-90.0,
        init_mode="spp",
    )
    assert summary["num_obs_total"] == 5
    lines = [
        ln for ln in out_csv.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")
    ]
    assert lines[0].startswith("ORIGIN,")
    assert lines[1].startswith("LEVER,0.000000,0.860000,-0.310000")
    assert lines[2] == "SAT_FRAME,tx"
    assert lines[3].startswith("INIT,")
    obs_rows = [ln.split(",") for ln in lines if ln.startswith("OBS,")]
    assert len(obs_rows) == 5
    assert all(len(r) == 23 for r in obs_rows)
