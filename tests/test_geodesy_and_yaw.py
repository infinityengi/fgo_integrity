from __future__ import annotations

import math

import numpy as np
import pytest

from fgo_integrity.geodesy import (
    C_LIGHT,
    OMEGA_E,
    ecef_to_enu,
    ecef_to_lla,
    enu_to_ecef,
    lla_to_ecef,
    novatel_azimuth_to_enu_yaw,
    rot_enu_to_ecef,
    sagnac_rotate,
    sat_el_az,
    verify_yaw_against_velocity,
    wrap_to_pi,
)


@pytest.mark.parametrize(
    ("lat_deg", "lon_deg", "alt_m"),
    [
        (22.302711, 114.177216, 15.4),  # Hong Kong (UrbanNav)
        (50.775346, 6.083887, 173.0),  # Aachen
        (0.0, 0.0, 0.0),
        (-33.8688, 151.2093, 42.0),
        (78.2232, 15.6267, 120.5),
    ],
)
def test_lla_ecef_round_trip(lat_deg: float, lon_deg: float, alt_m: float) -> None:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    ecef = lla_to_ecef(lat, lon, alt_m)
    lat2, lon2, alt2 = ecef_to_lla(ecef)
    ecef2 = lla_to_ecef(lat2, lon2, alt2)
    assert float(np.linalg.norm(ecef2 - ecef)) < 1e-8
    assert abs(alt2 - alt_m) < 1e-8


def test_ecef_enu_round_trip_single_and_batch() -> None:
    origin = lla_to_ecef(math.radians(22.31), math.radians(114.17), 12.0)
    pts_enu = np.array([[0.0, 0.0, 0.0], [120.5, -45.2, 8.3], [-500.0, 300.0, -2.5]])
    pts_ecef = enu_to_ecef(pts_enu, origin)
    recovered = ecef_to_enu(pts_ecef, origin)
    np.testing.assert_allclose(recovered, pts_enu, atol=1e-9)

    single = ecef_to_enu(enu_to_ecef(pts_enu[1], origin), origin)
    np.testing.assert_allclose(single, pts_enu[1], atol=1e-9)

    r_ne = rot_enu_to_ecef(math.radians(22.31), math.radians(114.17))
    np.testing.assert_allclose(r_ne.T @ r_ne, np.eye(3), atol=1e-15)
    assert pytest.approx(1.0, abs=1e-15) == float(np.linalg.det(r_ne))


def test_sagnac_rotate_matches_analytic_first_order() -> None:
    rx = lla_to_ecef(math.radians(22.3), math.radians(114.2), 20.0)
    sat = np.array([1.5e7, 1.8e7, 1.3e7], dtype=np.float64)
    tau = float(np.linalg.norm(sat - rx)) / C_LIGHT
    sat_rot = sagnac_rotate(sat, tau)

    range_diff = float(np.linalg.norm(sat_rot - rx) - np.linalg.norm(sat - rx))
    analytic = (OMEGA_E / C_LIGHT) * (sat[0] * rx[1] - sat[1] * rx[0])
    assert abs(range_diff - analytic) < 1e-3


def test_sat_el_az_zenith_and_cardinals() -> None:
    rx = lla_to_ecef(math.radians(22.3), math.radians(114.2), 0.0)
    zenith = enu_to_ecef(np.array([0.0, 0.0, 2.0e7]), rx)
    el, _ = sat_el_az(zenith, rx)
    assert math.isclose(math.degrees(el), 90.0, abs_tol=1e-6)

    east = enu_to_ecef(np.array([1.0e7, 0.0, 1.0e7]), rx)
    el_e, az_e = sat_el_az(east, rx)
    assert math.isclose(math.degrees(el_e), 45.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(az_e), 90.0, abs_tol=1e-3)


def test_novatel_azimuth_to_enu_yaw_all_quadrants() -> None:
    # North (0) -> ENU pi/2; East (pi/2) -> 0; South (pi) -> -pi/2; West (-pi/2) -> pi
    assert math.isclose(float(novatel_azimuth_to_enu_yaw(0.0)), 0.5 * math.pi, abs_tol=1e-12)
    assert math.isclose(float(novatel_azimuth_to_enu_yaw(0.5 * math.pi)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(novatel_azimuth_to_enu_yaw(math.pi)), -0.5 * math.pi, abs_tol=1e-12)
    west = float(novatel_azimuth_to_enu_yaw(-0.5 * math.pi))
    assert math.isclose(abs(west), math.pi, abs_tol=1e-12)
    assert math.isclose(float(wrap_to_pi(3.0 * math.pi)), math.pi, abs_tol=1e-12)


def test_verify_yaw_against_velocity_pass_and_fail() -> None:
    t = np.linspace(0.0, 10.0, 51)
    yaw_true = math.radians(32.0)
    speed = 5.0
    pos = np.column_stack([speed * math.cos(yaw_true) * t, speed * math.sin(yaw_true) * t, 0.0 * t])

    ok = verify_yaw_against_velocity(t, pos, np.full_like(t, yaw_true + math.radians(0.4)))
    assert ok.passed
    assert ok.num_straight_samples == 50
    assert ok.p95_abs_error_deg < 2.0

    bad = verify_yaw_against_velocity(t, pos, np.full_like(t, yaw_true + math.radians(90.0)))
    assert not bad.passed
    assert bad.mean_abs_error_deg > 85.0
