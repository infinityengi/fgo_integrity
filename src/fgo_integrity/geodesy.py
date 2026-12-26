"""WGS-84 geodesy, ENU/ECEF transforms, Sagnac correction, and yaw checks.

Clean-room Apache-2.0 implementation matching SPEC.md coordinate conventions:
  - Global frame: WGS-84 ECEF
  - Local frame: ENU anchored at the first valid fix ``p_0^e``
  - Body yaw: ENU counter-clockwise from East
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# WGS-84 defining constants
WGS84_A: float = 6378137.0
WGS84_F: float = 1.0 / 298.257223563
WGS84_B: float = WGS84_A * (1.0 - WGS84_F)
WGS84_E2: float = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2: float = (WGS84_A**2 - WGS84_B**2) / WGS84_B**2

# Earth rotation rate [rad/s] and speed of light [m/s] (SPEC.md §2.1)
OMEGA_E: float = 7.2921151467e-5
C_LIGHT: float = 299792458.0


@dataclass(frozen=True)
class YawCheckResult:
    """Summary of NovAtel-to-ENU yaw alignment against velocity heading."""

    num_samples: int
    num_straight_samples: int
    mean_abs_error_deg: float
    p95_abs_error_deg: float
    max_abs_error_deg: float
    threshold_deg: float
    passed: bool


def wrap_to_pi(angle_rad: float | FloatArray) -> float | FloatArray:
    """Wrap angle(s) in radians to ``(-pi, pi]``."""
    wrapped = (np.asarray(angle_rad, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi
    wrapped = np.where(wrapped <= -np.pi, wrapped + 2.0 * np.pi, wrapped)
    if np.ndim(angle_rad) == 0:
        return float(wrapped)
    return np.asarray(wrapped, dtype=np.float64)


def lla_to_ecef(lat_rad: float, lon_rad: float, alt_m: float) -> FloatArray:
    """Convert geodetic WGS-84 (lat [rad], lon [rad], alt [m]) to ECEF [m]."""
    sin_lat = float(np.sin(lat_rad))
    cos_lat = float(np.cos(lat_rad))
    sin_lon = float(np.sin(lon_rad))
    cos_lon = float(np.cos(lon_rad))
    n_rad = WGS84_A / float(np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat))
    x = (n_rad + alt_m) * cos_lat * cos_lon
    y = (n_rad + alt_m) * cos_lat * sin_lon
    z = (n_rad * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_lla(ecef: FloatArray) -> tuple[float, float, float]:
    """Convert WGS-84 ECEF coordinates [m] to (lat [rad], lon [rad], alt [m]).

    Uses Bowring's closed-form formula followed by fixed-point refinement to
    achieve sub-nanometer round-trip accuracy across Earth altitudes.
    """
    p = np.asarray(ecef, dtype=np.float64).reshape(3)
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    r = float(np.hypot(x, y))
    if r < 1e-12:
        lat = float(np.copysign(0.5 * np.pi, z))
        lon = 0.0
        alt = abs(z) - WGS84_B
        return lat, lon, alt

    lon = float(np.arctan2(y, x))
    theta = float(np.arctan2(z * WGS84_A, r * WGS84_B))
    sin_t = float(np.sin(theta))
    cos_t = float(np.cos(theta))
    lat = float(
        np.arctan2(
            z + WGS84_EP2 * WGS84_B * sin_t**3,
            r - WGS84_E2 * WGS84_A * cos_t**3,
        )
    )
    for _ in range(5):
        sin_lat = float(np.sin(lat))
        n_rad = WGS84_A / float(np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat))
        alt = r / float(np.cos(lat)) - n_rad
        lat_new = float(np.arctan2(z, r * (1.0 - WGS84_E2 * n_rad / (n_rad + alt))))
        if abs(lat_new - lat) < 1e-14:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = float(np.sin(lat))
    cos_lat = float(np.cos(lat))
    n_rad = WGS84_A / float(np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat))
    alt = r / cos_lat - n_rad if abs(cos_lat) > 1e-6 else z / sin_lat - n_rad * (1.0 - WGS84_E2)
    return lat, lon, float(alt)


def rot_enu_to_ecef(lat_rad: float, lon_rad: float) -> FloatArray:
    """Return the ``3x3`` rotation matrix ``R_n^e`` mapping ENU vectors to ECEF."""
    sin_lat = float(np.sin(lat_rad))
    cos_lat = float(np.cos(lat_rad))
    sin_lon = float(np.sin(lon_rad))
    cos_lon = float(np.cos(lon_rad))
    return np.array(
        [
            [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
            [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
            [0.0, cos_lat, sin_lat],
        ],
        dtype=np.float64,
    )


def ecef_to_enu(ecef: FloatArray, origin_ecef: FloatArray) -> FloatArray:
    """Transform ECEF position(s) of shape ``(3,)`` or ``(N, 3)`` to local ENU [m]."""
    pts = np.asarray(ecef, dtype=np.float64)
    origin = np.asarray(origin_ecef, dtype=np.float64).reshape(3)
    lat0, lon0, _ = ecef_to_lla(origin)
    r_en = rot_enu_to_ecef(lat0, lon0).T
    diff = pts - origin
    if pts.ndim == 1:
        return np.asarray(r_en @ diff, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] == 3:
        return np.asarray(diff @ r_en.T, dtype=np.float64)
    raise ValueError(f"Expected shape (3,) or (N, 3), got {pts.shape}.")


def enu_to_ecef(enu: FloatArray, origin_ecef: FloatArray) -> FloatArray:
    """Transform local ENU position(s) of shape ``(3,)`` or ``(N, 3)`` to ECEF [m]."""
    pts = np.asarray(enu, dtype=np.float64)
    origin = np.asarray(origin_ecef, dtype=np.float64).reshape(3)
    lat0, lon0, _ = ecef_to_lla(origin)
    r_ne = rot_enu_to_ecef(lat0, lon0)
    if pts.ndim == 1:
        return np.asarray(origin + r_ne @ pts, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] == 3:
        return np.asarray(origin + pts @ r_ne.T, dtype=np.float64)
    raise ValueError(f"Expected shape (3,) or (N, 3), got {pts.shape}.")


def sagnac_rotate(sat_pos_ecef: FloatArray, transit_time_s: float) -> FloatArray:
    """Apply passive Earth-rotation (Sagnac) correction to satellite ECEF position.

    Rotates ``sat_pos_ecef`` from the transmission-epoch ECEF frame into the
    reception-epoch ECEF frame using ``alpha = OMEGA_E * transit_time_s``:

        R_z(alpha) = [[cos(alpha), sin(alpha), 0],
                      [-sin(alpha), cos(alpha), 0],
                      [0, 0, 1]]

    To first order, ``||R_z(alpha) p_s - p_r|| = ||p_s - p_r|| + (omega_e/c)*(x_s*y_r - y_s*x_r)``.
    """
    p = np.asarray(sat_pos_ecef, dtype=np.float64).reshape(3)
    alpha = OMEGA_E * float(transit_time_s)
    c = float(np.cos(alpha))
    s = float(np.sin(alpha))
    return np.array(
        [
            c * p[0] + s * p[1],
            -s * p[0] + c * p[1],
            p[2],
        ],
        dtype=np.float64,
    )


def sat_el_az(sat_pos_ecef: FloatArray, rx_pos_ecef: FloatArray) -> tuple[float, float]:
    """Compute satellite (elevation [rad], azimuth [rad]) viewed from ``rx_pos_ecef``.

    Azimuth is clockwise from North in ``[0, 2*pi)``.
    """
    sat = np.asarray(sat_pos_ecef, dtype=np.float64).reshape(3)
    rx = np.asarray(rx_pos_ecef, dtype=np.float64).reshape(3)
    enu = ecef_to_enu(sat, rx)
    e, n, u = float(enu[0]), float(enu[1]), float(enu[2])
    horiz = float(np.hypot(e, n))
    el = float(np.arctan2(u, horiz))
    az = float(np.arctan2(e, n)) % (2.0 * np.pi)
    return el, az


def novatel_azimuth_to_enu_yaw(azimuth_rad: float | FloatArray) -> float | FloatArray:
    """Convert NovAtel NED azimuth (CW from North) to ENU yaw (CCW from East).

    Implements ``data/README.md`` Trap #2:
        ``yaw_enu = wrapToPi(pi / 2 - azimuth_novatel)``.
    """
    return wrap_to_pi(0.5 * np.pi - np.asarray(azimuth_rad, dtype=np.float64))


def verify_yaw_against_velocity(
    timestamps_s: FloatArray,
    enu_pos: FloatArray,
    yaw_enu_rad: FloatArray,
    *,
    min_speed_mps: float = 1.5,
    max_turn_rate_radps: float = 0.05,
    max_error_deg: float = 2.0,
) -> YawCheckResult:
    """Verify ENU yaw matches trajectory velocity heading on straight moving segments.

    Parameters
    ----------
    timestamps_s:
        Monotonic timestamps in seconds, shape ``(N,)``.
    enu_pos:
        Position trajectory in ENU meters, shape ``(N, 3)`` or ``(N, 2)``.
    yaw_enu_rad:
        Body ENU yaw angles in radians (CCW from East), shape ``(N,)``.
    min_speed_mps:
        Minimum horizontal speed to consider heading observable.
    max_turn_rate_radps:
        Maximum absolute yaw rate defining a straight segment.
    max_error_deg:
        Pass threshold for P95 absolute heading error in degrees.
    """
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    pos = np.asarray(enu_pos, dtype=np.float64)
    yaw = np.asarray(yaw_enu_rad, dtype=np.float64).reshape(-1)
    if t.size != pos.shape[0] or t.size != yaw.size:
        raise ValueError("timestamps_s, enu_pos, and yaw_enu_rad must share length N.")
    if t.size < 3:
        return YawCheckResult(
            num_samples=int(t.size),
            num_straight_samples=0,
            mean_abs_error_deg=float("nan"),
            p95_abs_error_deg=float("nan"),
            max_abs_error_deg=float("nan"),
            threshold_deg=max_error_deg,
            passed=False,
        )

    dt = np.diff(t)
    valid_dt = dt > 1e-6
    vel_e = np.zeros(t.size - 1, dtype=np.float64)
    vel_n = np.zeros(t.size - 1, dtype=np.float64)
    vel_e[valid_dt] = np.diff(pos[:, 0])[valid_dt] / dt[valid_dt]
    vel_n[valid_dt] = np.diff(pos[:, 1])[valid_dt] / dt[valid_dt]
    speed = np.hypot(vel_e, vel_n)

    dyaw = np.asarray(wrap_to_pi(np.diff(yaw)), dtype=np.float64)
    turn_rate = np.zeros(t.size - 1, dtype=np.float64)
    turn_rate[valid_dt] = np.abs(dyaw[valid_dt]) / dt[valid_dt]

    mask = valid_dt & (speed >= min_speed_mps) & (turn_rate <= max_turn_rate_radps)
    n_straight = int(np.sum(mask))
    if n_straight == 0:
        return YawCheckResult(
            num_samples=int(t.size),
            num_straight_samples=0,
            mean_abs_error_deg=float("nan"),
            p95_abs_error_deg=float("nan"),
            max_abs_error_deg=float("nan"),
            threshold_deg=max_error_deg,
            passed=False,
        )

    vel_heading = np.arctan2(vel_n[mask], vel_e[mask])
    yaw_mid = np.asarray(wrap_to_pi(yaw[:-1][mask] + 0.5 * dyaw[mask]), dtype=np.float64)
    abs_err_deg = np.rad2deg(
        np.abs(np.asarray(wrap_to_pi(yaw_mid - vel_heading), dtype=np.float64))
    )

    mean_err = float(np.mean(abs_err_deg))
    p95_err = float(np.percentile(abs_err_deg, 95))
    max_err = float(np.max(abs_err_deg))
    return YawCheckResult(
        num_samples=int(t.size),
        num_straight_samples=n_straight,
        mean_abs_error_deg=mean_err,
        p95_abs_error_deg=p95_err,
        max_abs_error_deg=max_err,
        threshold_deg=max_error_deg,
        passed=bool(p95_err < max_error_deg),
    )
