from __future__ import annotations

import math

import numpy as np

from fgo_integrity.geodesy import (
    C_LIGHT,
    OMEGA_E,
    enu_to_ecef,
    lla_to_ecef,
    sagnac_rotate,
    sat_el_az,
)
from fgo_integrity.rinex import (
    LAMBDA_L1_M,
    SYS_GAL,
    SYS_GPS,
    EphemerisRecord,
    GnssEpoch,
    RawSatObs,
    compute_sat_state,
    datetime_to_gps_week_tow,
    gps_week_tow_to_unix_s,
    saastamoinen_tropo_m,
)
from fgo_integrity.spp import evaluate_spp_trajectory, solve_spp_sequence


def _make_constellation() -> tuple[list[EphemerisRecord], int, float]:
    week, tow = datetime_to_gps_week_tow(2024, 5, 15, 12, 0, 0.0)
    t_eph = week * 604800.0 + tow
    recs: list[EphemerisRecord] = []
    # Place constellation arcs cleanly across the sky above Hong Kong (lon ~114.2 deg E).
    lon_hk = math.radians(114.1772)
    omega_base = lon_hk + OMEGA_E * tow
    specs = [
        (SYS_GPS, 1, 5153.6, 0.35, omega_base + 0.05, 0.96),
        (SYS_GPS, 2, 5153.6, 0.15, omega_base - 0.55, 0.96),
        (SYS_GPS, 3, 5153.6, 0.75, omega_base - 0.45, 0.96),
        (SYS_GPS, 4, 5153.6, 0.10, omega_base + 0.55, 0.96),
        (SYS_GPS, 5, 5153.6, 0.80, omega_base + 0.40, 0.96),
        (SYS_GPS, 6, 5153.6, 0.48, omega_base - 0.15, 0.96),
        (SYS_GAL, 11, 5440.6, 0.25, omega_base + 0.28, 0.98),
        (SYS_GAL, 12, 5440.6, 0.65, omega_base + 0.10, 0.98),
        (SYS_GAL, 13, 5440.6, 0.30, omega_base - 0.35, 0.98),
        (SYS_GAL, 14, 5440.6, 0.95, omega_base - 0.10, 0.98),
    ]
    for sys_id, prn, sqrt_a, m0, omega0, inc in specs:
        recs.append(
            EphemerisRecord(
                sys=sys_id,
                prn=prn,
                toc_gps_s=t_eph,
                toe_gps_s=t_eph,
                week=week,
                af0=1.5e-5,
                af1=-2.0e-12,
                af2=0.0,
                crs=12.0,
                delta_n=3.5e-9,
                m0=m0,
                cuc=1.0e-6,
                ecc=0.004,
                cus=2.0e-6,
                sqrt_a=sqrt_a,
                cic=1.0e-8,
                omega0=omega0,
                cis=-1.0e-8,
                i0=inc,
                crc=220.0,
                omega=0.0,
                omega_dot=-8.0e-9,
                idot=1.0e-10,
                tgd=-5.0e-9,
            )
        )
    return recs, week, tow


def test_spp_multi_constellation_accuracy_velocity_and_clock_jump() -> None:
    rng = np.random.default_rng(123)
    ephem, week, tow0 = _make_constellation()
    origin_ecef = lla_to_ecef(math.radians(22.3027), math.radians(114.1772), 15.0)
    vel_enu = np.array([6.0, 2.5, 0.0], dtype=np.float64)
    vel_ecef = enu_to_ecef(vel_enu, origin_ecef) - origin_ecef

    clk_gps_base = 1234.5
    clk_gal_base = 1252.0  # distinct inter-system bias (17.5 m)
    clk_drift_mps = 1.8

    epochs: list[GnssEpoch] = []
    gt_t: list[float] = []
    gt_enu: list[np.ndarray] = []

    for k in range(10):
        t_off = float(k)
        tow = tow0 + t_off
        unix_s = gps_week_tow_to_unix_s(week, tow)
        t_rx = week * 604800.0 + tow
        pos_enu = vel_enu * t_off
        rx_ecef = enu_to_ecef(pos_enu, origin_ecef)

        # Inject a +1 ms receiver clock step at epoch k == 5
        step_m = C_LIGHT * 1e-3 if k >= 5 else 0.0
        clk_gps = clk_gps_base + clk_drift_mps * t_off + step_m
        clk_gal = clk_gal_base + clk_drift_mps * t_off + step_m

        obs_list: list[RawSatObs] = []
        for eph in ephem:
            # Iterative transit-time solution for clean synthetic observables
            tau = 0.075
            for _ in range(4):
                st = compute_sat_state(eph, t_rx - tau)
                p_s = sagnac_rotate(st.pos_ecef_m, tau)
                tau = float(np.linalg.norm(p_s - rx_ecef)) / C_LIGHT
            el, _ = sat_el_az(p_s, rx_ecef)
            if el < math.radians(10.0):
                continue
            tropo = saastamoinen_tropo_m(el, 15.0)
            rng_true = float(np.linalg.norm(p_s - rx_ecef))
            clk_r = clk_gps if eph.sys == SYS_GPS else clk_gal
            pr = rng_true + clk_r - C_LIGHT * st.clock_bias_s + tropo + float(rng.normal(0.0, 0.15))

            u = (p_s - rx_ecef) / rng_true
            sagnac_rate = (OMEGA_E / C_LIGHT) * (
                st.vel_ecef_mps[0] * rx_ecef[1]
                + p_s[0] * vel_ecef[1]
                - st.vel_ecef_mps[1] * rx_ecef[0]
                - p_s[1] * vel_ecef[0]
            )
            rr = float(u @ (st.vel_ecef_mps - vel_ecef)) + sagnac_rate + clk_drift_mps
            rr -= C_LIGHT * st.clock_drift_sps
            dop_hz = -rr / LAMBDA_L1_M

            obs_list.append(
                RawSatObs(
                    sys=eph.sys,
                    prn=eph.prn,
                    signal=0,
                    pseudorange_m=pr,
                    doppler_hz=dop_hz,
                    cn0_dbhz=44.0,
                )
            )

        assert len(obs_list) >= 6
        epochs.append(
            GnssEpoch(unix_time_s=unix_s, gps_week=week, gps_tow_s=tow, obs=tuple(obs_list))
        )
        gt_t.append(unix_s)
        gt_enu.append(pos_enu)

    results = solve_spp_sequence(epochs, ephem, origin_ecef=origin_ecef)
    assert all(r.converged for r in results)
    assert [i for i, r in enumerate(results) if r.clock_jump] == [5]

    summary = evaluate_spp_trajectory(results, np.asarray(gt_t), np.vstack(gt_enu))
    assert summary.num_matched == 10
    assert summary.passed_3m_gate
    assert summary.rmse_h_m < 0.5

    # Inter-system clock bias separation & Doppler velocity recovery
    assert math.isclose(
        results[2].clock_bias_m[SYS_GAL] - results[2].clock_bias_m[SYS_GPS],
        clk_gal_base - clk_gps_base,
        abs_tol=0.6,
    )
    assert results[2].vel_ecef_mps is not None
    assert float(np.linalg.norm(results[2].vel_ecef_mps - vel_ecef)) < 0.05
    assert results[2].clock_drift_mps is not None
    assert abs(results[2].clock_drift_mps - clk_drift_mps) < 0.05
