"""Clean-room RINEX 3.xx parser (GPS + Galileo), Keplerian ephemeris, and clock-jump check.

Implements the M01 Escape Hatch scope (GPS + Galileo L1/E1 first) with zero GPL
dependencies (Invariant I7). Supports:
  - RINEX 3.xx navigation files (``G`` GPS, ``E`` Galileo broadcast ephemeris)
  - RINEX 3.xx observation files (``C1C``/``C1X``/``C1W``, ``D1C``/``D1X``, ``S1C``/``S1X``)
  - IS-GPS-200 / Galileo OS-SIS-ICD ECEF satellite state & relativistic clock model
  - Saastamoinen tropospheric delay model
  - u-blox +-1 ms clock-jump detector (``SPEC.md`` §2.4, Trap #1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.geodesy import C_LIGHT, OMEGA_E

FloatArray = NDArray[np.float64]

# Constellation IDs matching ros2_ws/src/fgo_integrity_msgs/msg/GnssObs.msg
SYS_GPS: int = 0
SYS_GAL: int = 1
SYS_BDS: int = 2
SYS_GLO: int = 3

SYS_CHAR_TO_ID: dict[str, int] = {"G": SYS_GPS, "E": SYS_GAL, "C": SYS_BDS, "R": SYS_GLO}
SYS_ID_TO_CHAR: dict[int, str] = {v: k for k, v in SYS_CHAR_TO_ID.items()}

FREQ_L1_HZ: float = 1575.42e6
LAMBDA_L1_M: float = C_LIGHT / FREQ_L1_HZ

# Gravitational parameters [m^3/s^2] and relativistic clock factors [s/sqrt(m)]
MU_GPS: float = 3.986005e14
MU_GAL: float = 3.986004418e14
F_REL_GPS: float = -4.442807633e-10
F_REL_GAL: float = -4.442807309e-10

# GPS epoch: 1980-01-06 00:00:00 UTC
_GPS_EPOCH_UNIX_S: float = 315964800.0
_SECONDS_PER_WEEK: float = 604800.0
_HALF_WEEK: float = 302400.0
_DEFAULT_GPS_UTC_LEAP_S: float = 18.0


@dataclass(frozen=True)
class EphemerisRecord:
    """Broadcast Keplerian ephemeris record for GPS or Galileo."""

    sys: int
    prn: int
    toc_gps_s: float
    toe_gps_s: float
    week: int
    af0: float
    af1: float
    af2: float
    crs: float
    delta_n: float
    m0: float
    cuc: float
    ecc: float
    cus: float
    sqrt_a: float
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    omega: float
    omega_dot: float
    idot: float
    tgd: float = 0.0
    health: int = 0


@dataclass(frozen=True)
class SatState:
    """Satellite ECEF position, velocity, and clock bias/drift at transmission time."""

    pos_ecef_m: FloatArray
    vel_ecef_mps: FloatArray
    clock_bias_s: float
    clock_drift_sps: float


@dataclass(frozen=True)
class RawSatObs:
    """Single-frequency (L1/E1) raw GNSS observation for one satellite."""

    sys: int
    prn: int
    signal: int
    pseudorange_m: float
    doppler_hz: float
    cn0_dbhz: float
    locktime_s: float = 0.0


@dataclass(frozen=True)
class GnssEpoch:
    """One epoch of raw GNSS observations."""

    unix_time_s: float
    gps_week: int
    gps_tow_s: float
    obs: tuple[RawSatObs, ...]

    @property
    def gps_time_s(self) -> float:
        """Continuous GPS time in seconds since GPS epoch."""
        return float(self.gps_week) * _SECONDS_PER_WEEK + self.gps_tow_s


@dataclass(frozen=True)
class ClockJumpEvent:
    """Detected receiver clock step (e.g. u-blox +-1 ms reset)."""

    epoch_index: int
    unix_time_s: float
    median_delta_pr_m: float
    num_common_sats: int


def datetime_to_gps_week_tow(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: float,
    *,
    is_gps_time: bool = True,
    leap_seconds: float = _DEFAULT_GPS_UTC_LEAP_S,
) -> tuple[int, float]:
    """Convert calendar timestamp to ``(gps_week, gps_tow_s)``."""
    sec_int = math.floor(second)
    frac_s = second - sec_int
    dt = datetime(year, month, day, hour, minute, sec_int, tzinfo=UTC)
    unix_s = dt.timestamp() + frac_s
    gps_s = unix_s - _GPS_EPOCH_UNIX_S
    if not is_gps_time:
        gps_s += leap_seconds
    week = math.floor(gps_s / _SECONDS_PER_WEEK)
    tow = gps_s - week * _SECONDS_PER_WEEK
    return week, float(tow)


def gps_week_tow_to_unix_s(
    week: int, tow_s: float, *, leap_seconds: float = _DEFAULT_GPS_UTC_LEAP_S
) -> float:
    """Convert ``(gps_week, gps_tow_s)`` to POSIX Unix timestamp [s]."""
    return _GPS_EPOCH_UNIX_S + float(week) * _SECONDS_PER_WEEK + float(tow_s) - leap_seconds


def _parse_rinex_float(field: str) -> float:
    """Parse a RINEX fixed-width floating-point field supporting Fortran ``D`` exponents."""
    s = field.strip().replace("D", "E").replace("d", "e")
    if not s:
        return 0.0
    return float(s)


def _split_nav_fields(
    line: str, start_col: int = 4, width: int = 19, count: int = 4
) -> list[float]:
    """Split a RINEX 3 navigation record line into fixed-width float values."""
    vals: list[float] = []
    for i in range(count):
        c0 = start_col + i * width
        vals.append(_parse_rinex_float(line[c0 : c0 + width]))
    return vals


def parse_rinex3_nav(path: str | Path, *, include_unhealthy: bool = False) -> list[EphemerisRecord]:
    """Parse a RINEX 3.xx navigation file for GPS (``G``) and Galileo (``E``).

    Parameters
    ----------
    path:
        Path to RINEX 3.xx navigation file.
    include_unhealthy:
        If ``False`` (default), skip records whose health flag is non-zero.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header_end = -1
    for idx, line in enumerate(lines):
        if "END OF HEADER" in line:
            header_end = idx
            break
    if header_end < 0:
        raise ValueError(f"RINEX nav file missing END OF HEADER: {path}")

    records: list[EphemerisRecord] = []
    i = header_end + 1
    while i < len(lines):
        head = lines[i]
        if not head.strip():
            i += 1
            continue
        sys_char = head[0]
        if sys_char not in ("G", "E"):
            # Advance past non-GPS/GAL record (GLONASS/SBAS = 4 lines, others = 8 lines)
            i += 4 if sys_char in ("R", "S") else 8
            continue
        if i + 7 >= len(lines):
            break

        prn = int(head[1:3])
        year = int(head[4:8])
        month = int(head[9:11])
        day = int(head[12:14])
        hour = int(head[15:17])
        minute = int(head[18:20])
        second = float(head[21:23])
        af0, af1, af2 = _split_nav_fields(head, start_col=23, width=19, count=3)

        b1 = _split_nav_fields(lines[i + 1])
        b2 = _split_nav_fields(lines[i + 2])
        b3 = _split_nav_fields(lines[i + 3])
        b4 = _split_nav_fields(lines[i + 4])
        b5 = _split_nav_fields(lines[i + 5])
        b6 = _split_nav_fields(lines[i + 6])
        i += 8

        toc_week, toc_tow = datetime_to_gps_week_tow(
            year, month, day, hour, minute, second, is_gps_time=True
        )
        toe_tow = b3[0]
        week_raw = round(b5[2]) if b5[2] > 0.0 else toc_week
        # Adjust week rollover relative to toc_week when Galileo/GPS week differs slightly
        week = week_raw if abs(week_raw - toc_week) <= 1 else toc_week
        toc_gps_s = float(toc_week) * _SECONDS_PER_WEEK + toc_tow
        toe_gps_s = float(week) * _SECONDS_PER_WEEK + toe_tow
        health = round(b6[1])

        if not include_unhealthy and health != 0:
            continue

        # Galileo I/NAV (E1-B/E5b-I, data source bits 0/2/9) carries BGD E5b/E1 in b6[3];
        # F/NAV (E5a-I) leaves b6[3] == 0 and provides BGD E5a/E1 in b6[2].
        if sys_char == "E":
            data_source = round(b5[1])
            is_inav = (data_source & 0x205) != 0
            tgd = b6[3] if is_inav and b6[3] != 0.0 else b6[2]
        else:
            tgd = b6[2]

        records.append(
            EphemerisRecord(
                sys=SYS_CHAR_TO_ID[sys_char],
                prn=prn,
                toc_gps_s=toc_gps_s,
                toe_gps_s=toe_gps_s,
                week=week,
                af0=af0,
                af1=af1,
                af2=af2,
                crs=b1[1],
                delta_n=b1[2],
                m0=b1[3],
                cuc=b2[0],
                ecc=b2[1],
                cus=b2[2],
                sqrt_a=b2[3],
                cic=b3[1],
                omega0=b3[2],
                cis=b3[3],
                i0=b4[0],
                crc=b4[1],
                omega=b4[2],
                omega_dot=b4[3],
                idot=b5[0],
                tgd=tgd,
                health=health,
            )
        )
    return records


def _choose_code(obs_types: list[str], candidates: tuple[str, ...]) -> int | None:
    """Return index of first matching observation code from ``candidates``."""
    for code in candidates:
        if code in obs_types:
            return obs_types.index(code)
    return None


def _parse_obs_slot(line: str, slot_idx: int) -> float | None:
    """Extract numeric value from a 16-character RINEX 3 observation field."""
    c0 = 3 + slot_idx * 16
    field = line[c0 : c0 + 14].strip()
    if not field:
        return None
    try:
        return float(field)
    except ValueError:
        return None


def parse_rinex3_obs(
    path: str | Path, *, leap_seconds: float = _DEFAULT_GPS_UTC_LEAP_S
) -> list[GnssEpoch]:
    """Parse a RINEX 3.xx observation file for GPS (``G``) and Galileo (``E``) L1/E1."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    obs_types: dict[str, list[str]] = {}
    current_sys: str | None = None
    header_end = -1
    time_system = "GPS"

    for idx, line in enumerate(lines):
        label = line[60:].strip() if len(line) > 60 else ""
        if label == "SYS / # / OBS TYPES":
            if line[0] != " ":
                current_sys = line[0]
                obs_types[current_sys] = []
            if current_sys is not None:
                obs_types[current_sys].extend(line[7:60].split())
        elif label == "TIME OF FIRST OBS":
            ts = line[48:51].strip()
            if ts:
                time_system = ts
        elif label == "END OF HEADER":
            header_end = idx
            break

    if header_end < 0:
        raise ValueError(f"RINEX obs file missing END OF HEADER: {path}")

    pr_pref = {"G": ("C1C", "C1W", "C1X", "C1L"), "E": ("C1C", "C1X", "C1B")}
    dop_pref = {"G": ("D1C", "D1W", "D1X", "D1L"), "E": ("D1C", "D1X", "D1B")}
    cn0_pref = {"G": ("S1C", "S1W", "S1X", "S1L"), "E": ("S1C", "S1X", "S1B")}

    is_gps_time = time_system in ("GPS", "GAL", "QZS", "BDS")
    epochs: list[GnssEpoch] = []
    i = header_end + 1
    while i < len(lines):
        line = lines[i]
        if not line.startswith(">"):
            i += 1
            continue
        parts = line[1:].split()
        if len(parts) < 8:
            i += 1
            continue
        year = int(parts[0])
        month = int(parts[1])
        day = int(parts[2])
        hour = int(parts[3])
        minute = int(parts[4])
        second = float(parts[5])
        flag = int(parts[6])
        num_sats = int(parts[7])
        i += 1

        if flag not in (0, 1):
            i += num_sats
            continue

        week, tow = datetime_to_gps_week_tow(
            year,
            month,
            day,
            hour,
            minute,
            second,
            is_gps_time=is_gps_time,
            leap_seconds=leap_seconds,
        )
        unix_s = gps_week_tow_to_unix_s(week, tow, leap_seconds=leap_seconds)
        sat_obs: list[RawSatObs] = []

        for _ in range(num_sats):
            if i >= len(lines):
                break
            oline = lines[i]
            i += 1
            if len(oline) < 3:
                continue
            sys_char = oline[0]
            if sys_char not in ("G", "E") or sys_char not in obs_types:
                continue
            try:
                prn = int(oline[1:3])
            except ValueError:
                continue

            codes = obs_types[sys_char]
            idx_pr = _choose_code(codes, pr_pref[sys_char])
            if idx_pr is None:
                continue
            pr = _parse_obs_slot(oline, idx_pr)
            if pr is None or not (1.0e7 < pr < 5.0e7):
                continue

            idx_dop = _choose_code(codes, dop_pref[sys_char])
            idx_cn0 = _choose_code(codes, cn0_pref[sys_char])
            dop = _parse_obs_slot(oline, idx_dop) if idx_dop is not None else None
            cn0 = _parse_obs_slot(oline, idx_cn0) if idx_cn0 is not None else None

            sat_obs.append(
                RawSatObs(
                    sys=SYS_CHAR_TO_ID[sys_char],
                    prn=prn,
                    signal=0,
                    pseudorange_m=float(pr),
                    doppler_hz=float(dop) if dop is not None else 0.0,
                    cn0_dbhz=float(cn0) if cn0 is not None else 35.0,
                    locktime_s=0.0,
                )
            )

        epochs.append(
            GnssEpoch(
                unix_time_s=unix_s,
                gps_week=week,
                gps_tow_s=tow,
                obs=tuple(sat_obs),
            )
        )
    return epochs


def select_ephemeris(
    records: list[EphemerisRecord],
    sys: int,
    prn: int,
    gps_time_s: float,
    *,
    max_age_s: float = 7200.0,
) -> EphemerisRecord | None:
    """Select the closest valid ephemeris record for ``(sys, prn)`` at ``gps_time_s``."""
    best: EphemerisRecord | None = None
    best_dt = math.inf
    for rec in records:
        if rec.sys != sys or rec.prn != prn:
            continue
        dt = abs(gps_time_s - rec.toe_gps_s)
        if dt <= max_age_s and dt < best_dt:
            best = rec
            best_dt = dt
    return best


def _kepler_pos_clock(
    eph: EphemerisRecord, t_tx_gps_s: float, *, dt_s: float = 0.0
) -> tuple[FloatArray, float]:
    """Evaluate Keplerian ECEF position [m] and total satellite clock bias [s]."""
    mu = MU_GAL if eph.sys == SYS_GAL else MU_GPS
    f_rel = F_REL_GAL if eph.sys == SYS_GAL else F_REL_GPS

    a = eph.sqrt_a * eph.sqrt_a
    n0 = math.sqrt(mu / (a * a * a))
    n = n0 + eph.delta_n

    tk = (t_tx_gps_s - eph.toe_gps_s) + dt_s
    while tk > _HALF_WEEK:
        tk -= _SECONDS_PER_WEEK
    while tk < -_HALF_WEEK:
        tk += _SECONDS_PER_WEEK

    mk = eph.m0 + n * tk
    ek = mk
    for _ in range(10):
        ek_next = mk + eph.ecc * math.sin(ek)
        if abs(ek_next - ek) < 1e-13:
            ek = ek_next
            break
        ek = ek_next

    sin_e = math.sin(ek)
    cos_e = math.cos(ek)
    denom = 1.0 - eph.ecc * cos_e
    sin_v = math.sqrt(1.0 - eph.ecc * eph.ecc) * sin_e / denom
    cos_v = (cos_e - eph.ecc) / denom
    vk = math.atan2(sin_v, cos_v)

    phi_k = vk + eph.omega
    sin_2phi = math.sin(2.0 * phi_k)
    cos_2phi = math.cos(2.0 * phi_k)

    uk = phi_k + eph.cus * sin_2phi + eph.cuc * cos_2phi
    rk = a * denom + eph.crs * sin_2phi + eph.crc * cos_2phi
    ik = eph.i0 + eph.idot * tk + eph.cis * sin_2phi + eph.cic * cos_2phi

    xk_orb = rk * math.cos(uk)
    yk_orb = rk * math.sin(uk)

    toe_tow = eph.toe_gps_s - float(eph.week) * _SECONDS_PER_WEEK
    omega_k = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * toe_tow

    cos_ok = math.cos(omega_k)
    sin_ok = math.sin(omega_k)
    cos_ik = math.cos(ik)
    sin_ik = math.sin(ik)

    x = xk_orb * cos_ok - yk_orb * cos_ik * sin_ok
    y = xk_orb * sin_ok + yk_orb * cos_ik * cos_ok
    z = yk_orb * sin_ik

    tc = (t_tx_gps_s - eph.toc_gps_s) + dt_s
    while tc > _HALF_WEEK:
        tc -= _SECONDS_PER_WEEK
    while tc < -_HALF_WEEK:
        tc += _SECONDS_PER_WEEK

    dt_rel = f_rel * eph.ecc * eph.sqrt_a * sin_e
    clk_bias = eph.af0 + eph.af1 * tc + eph.af2 * tc * tc + dt_rel - eph.tgd
    return np.array([x, y, z], dtype=np.float64), float(clk_bias)


def compute_sat_state(eph: EphemerisRecord, t_tx_gps_s: float) -> SatState:
    """Compute satellite ECEF position, velocity, and clock bias/drift at ``t_tx_gps_s``."""
    pos, clk = _kepler_pos_clock(eph, t_tx_gps_s)
    # Apply offset directly to tk/tc to avoid float64 cancellation against ~1.4e9 s GPS time.
    dt = 0.01
    pos_p, clk_p = _kepler_pos_clock(eph, t_tx_gps_s, dt_s=dt)
    pos_m, clk_m = _kepler_pos_clock(eph, t_tx_gps_s, dt_s=-dt)
    vel = (pos_p - pos_m) / (2.0 * dt)
    clk_drift = (clk_p - clk_m) / (2.0 * dt)
    return SatState(
        pos_ecef_m=pos,
        vel_ecef_mps=np.asarray(vel, dtype=np.float64),
        clock_bias_s=clk,
        clock_drift_sps=float(clk_drift),
    )


def saastamoinen_tropo_m(elevation_rad: float, alt_m: float = 0.0) -> float:
    """Estimate slant tropospheric delay [m] with a standard Saastamoinen model."""
    el = max(float(elevation_rad), math.radians(5.0))
    h_km = max(float(alt_m), 0.0) * 1e-3
    pressure_hpa = 1013.25 * max(1.0 - 2.2557e-5 * float(alt_m), 0.1) ** 5.2568
    temp_k = max(288.15 - 6.5 * h_km, 200.0)
    rh = 0.5
    e_hpa = rh * 6.108 * math.exp((17.15 * temp_k - 4684.0) / (temp_k - 38.45))
    z_hyd = 0.002277 * pressure_hpa
    z_wet = 0.002277 * (1255.0 / temp_k + 0.05) * e_hpa
    return float((z_hyd + z_wet) / math.sin(el))


def detect_clock_jumps(
    epochs: list[GnssEpoch], *, threshold_m: float = 1e5
) -> list[ClockJumpEvent]:
    """Detect receiver clock resets where ``|median(delta_pr)| > threshold_m``.

    Implements ``SPEC.md`` §2.4 and ``data/README.md`` Trap #1 (u-blox +-1 ms step
    produces ~+-299.8 km pseudorange jump across all tracked satellites).
    """
    events: list[ClockJumpEvent] = []
    for idx in range(1, len(epochs)):
        prev_map = {(o.sys, o.prn, o.signal): o.pseudorange_m for o in epochs[idx - 1].obs}
        deltas = [
            o.pseudorange_m - prev_map[(o.sys, o.prn, o.signal)]
            for o in epochs[idx].obs
            if (o.sys, o.prn, o.signal) in prev_map
        ]
        if len(deltas) < 2:
            continue
        med_delta = float(np.median(np.asarray(deltas, dtype=np.float64)))
        if abs(med_delta) > threshold_m:
            events.append(
                ClockJumpEvent(
                    epoch_index=idx,
                    unix_time_s=epochs[idx].unix_time_s,
                    median_delta_pr_m=med_delta,
                    num_common_sats=len(deltas),
                )
            )
    return events
