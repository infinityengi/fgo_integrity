from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from fgo_integrity.rinex import (
    SYS_GAL,
    SYS_GPS,
    EphemerisRecord,
    GnssEpoch,
    RawSatObs,
    compute_sat_state,
    datetime_to_gps_week_tow,
    detect_clock_jumps,
    parse_rinex3_nav,
    parse_rinex3_obs,
    saastamoinen_tropo_m,
    select_ephemeris,
)


def _fmt_d(val: float) -> str:
    return f"{val:19.12E}".replace("E", "D")


def _build_nav_block(
    sys_char: str, prn: int, sqrt_a: float, toe_tow: float, week: int, health: float = 0.0
) -> str:
    header = (
        f"{sys_char}{prn:02d} 2024 05 15 12 00 00{_fmt_d(1.2e-4)}{_fmt_d(-3.4e-12)}{_fmt_d(0.0)}"
    )
    l1 = f"    {_fmt_d(42.0)}{_fmt_d(18.5)}{_fmt_d(4.1e-9)}{_fmt_d(0.5)}"
    l2 = f"    {_fmt_d(1.0e-6)}{_fmt_d(0.005)}{_fmt_d(2.0e-6)}{_fmt_d(sqrt_a)}"
    l3 = f"    {_fmt_d(toe_tow)}{_fmt_d(1.0e-8)}{_fmt_d(1.1)}{_fmt_d(-1.0e-8)}"
    l4 = f"    {_fmt_d(0.96)}{_fmt_d(240.0)}{_fmt_d(-0.7)}{_fmt_d(-8.0e-9)}"
    l5 = f"    {_fmt_d(1.0e-10)}{_fmt_d(0.0)}{_fmt_d(float(week))}{_fmt_d(0.0)}"
    l6 = f"    {_fmt_d(2.0)}{_fmt_d(health)}{_fmt_d(-1.0e-8)}{_fmt_d(0.0)}"
    l7 = f"    {_fmt_d(toe_tow)}{_fmt_d(4.0)}{_fmt_d(0.0)}{_fmt_d(0.0)}"
    return "\n".join([header, l1, l2, l3, l4, l5, l6, l7])


def test_parse_rinex3_nav_and_kepler_state(tmp_path: Path) -> None:
    week, tow = datetime_to_gps_week_tow(2024, 5, 15, 12, 0, 0.0)
    nav_text = "\n".join(
        [
            "     3.04           N: GNSS NAV DATA    M: Mixed            RINEX VERSION / TYPE",
            "                                                            END OF HEADER",
            _build_nav_block("G", 5, 5153.6, tow, week, health=0.0),
            _build_nav_block("E", 11, 5440.6, tow, week, health=0.0),
            _build_nav_block("G", 9, 5153.6, tow, week, health=1.0),  # unhealthy, filtered
        ]
    )
    nav_path = tmp_path / "test.rnx"
    nav_path.write_text(nav_text, encoding="utf-8")

    records = parse_rinex3_nav(nav_path)
    assert len(records) == 2
    g5 = select_ephemeris(records, SYS_GPS, 5, week * 604800.0 + tow + 120.0)
    e11 = select_ephemeris(records, SYS_GAL, 11, week * 604800.0 + tow + 120.0)
    assert g5 is not None
    assert e11 is not None
    assert select_ephemeris(records, SYS_GPS, 9, week * 604800.0 + tow) is None

    st_g = compute_sat_state(g5, week * 604800.0 + tow + 120.0)
    st_e = compute_sat_state(e11, week * 604800.0 + tow + 120.0)
    # Orbital radii: GPS ~26,560 km, Galileo ~29,600 km
    assert 2.60e7 < float(np.linalg.norm(st_g.pos_ecef_m)) < 2.72e7
    assert 2.90e7 < float(np.linalg.norm(st_e.pos_ecef_m)) < 3.02e7

    # Cross-check velocity via dt=1.0 s (avoids float64 cancellation on t0 ~ 1.4e9)
    dt = 1.0
    t0 = week * 604800.0 + tow + 120.0
    p_plus = compute_sat_state(g5, t0 + dt).pos_ecef_m
    p_minus = compute_sat_state(g5, t0 - dt).pos_ecef_m
    vel_fd = (p_plus - p_minus) / (2.0 * dt)
    assert float(np.linalg.norm(st_g.vel_ecef_mps - vel_fd)) < 1e-3


def test_parse_rinex3_obs_and_tropo(tmp_path: Path) -> None:
    obs_text = "\n".join(
        [
            "     3.02           OBSERVATION DATA    M (Mixed)           RINEX VERSION / TYPE",
            "G    3 C1C D1C S1C                                          SYS / # / OBS TYPES",
            "E    3 C1X D1X S1X                                          SYS / # / OBS TYPES",
            "  2024    05    15    12    00    0.0000000     GPS         TIME OF FIRST OBS",
            "                                                            END OF HEADER",
            "> 2024 05 15 12 00 00.0000000  0  2",
            "G05  21234567.123  -1234.567        45.250",
            "E11  23456789.456    987.654        42.750",
        ]
    )
    obs_path = tmp_path / "test.obs"
    obs_path.write_text(obs_text, encoding="utf-8")

    epochs = parse_rinex3_obs(obs_path)
    assert len(epochs) == 1
    assert len(epochs[0].obs) == 2
    g5, e11 = epochs[0].obs
    assert g5.sys == SYS_GPS
    assert g5.prn == 5
    assert math.isclose(g5.pseudorange_m, 21234567.123, abs_tol=1e-3)
    assert math.isclose(g5.doppler_hz, -1234.567, abs_tol=1e-3)
    assert math.isclose(g5.cn0_dbhz, 45.25, abs_tol=1e-2)
    assert e11.sys == SYS_GAL
    assert e11.prn == 11

    z_tropo = saastamoinen_tropo_m(math.radians(90.0), alt_m=0.0)
    low_tropo = saastamoinen_tropo_m(math.radians(15.0), alt_m=0.0)
    assert 2.2 < z_tropo < 2.6
    assert low_tropo > 3.5 * z_tropo


def test_detect_clock_jumps_ublox_1ms() -> None:
    def _mk_epoch(t: float, offset_m: float) -> GnssEpoch:
        obs = tuple(
            RawSatObs(
                sys=SYS_GPS,
                prn=prn,
                signal=0,
                pseudorange_m=2.1e7 + prn * 1e5 + offset_m,
                doppler_hz=0.0,
                cn0_dbhz=42.0,
            )
            for prn in (1, 3, 5, 7)
        )
        return GnssEpoch(unix_time_s=t, gps_week=2314, gps_tow_s=t, obs=obs)

    epochs = [
        _mk_epoch(0.0, 0.0),
        _mk_epoch(1.0, 15.0),  # normal motion
        _mk_epoch(2.0, 299792.458),  # +1 ms jump
        _mk_epoch(3.0, 299792.458 - 299792.458),  # -1 ms jump
    ]
    events = detect_clock_jumps(epochs)
    assert [ev.epoch_index for ev in events] == [2, 3]
    assert events[0].median_delta_pr_m > 2.9e5
    assert events[1].median_delta_pr_m < -2.9e5
    # Verify EphemerisRecord is importable & frozen
    assert EphemerisRecord.__dataclass_params__.frozen  # type: ignore[attr-defined]
