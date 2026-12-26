"""Multi-constellation (GPS + Galileo) WLS Single-Point Positioning sanity check.

Used in M01 to verify RINEX parsing, ephemeris math, Sagnac rotation, clock-jump
handling, and coordinate frames against the ``< 3 m`` open-sky gate before C++
GTSAM integration in M02.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import (
    C_LIGHT,
    OMEGA_E,
    ecef_to_enu,
    ecef_to_lla,
    rot_enu_to_ecef,
    sagnac_rotate,
    sat_el_az,
)
from fgo_integrity.rinex import (
    LAMBDA_L1_M,
    EphemerisRecord,
    GnssEpoch,
    RawSatObs,
    compute_sat_state,
    detect_clock_jumps,
    saastamoinen_tropo_m,
    select_ephemeris,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SPPEpochResult:
    """Single-epoch WLS SPP solution."""

    unix_time_s: float
    pos_ecef_m: FloatArray
    pos_enu_m: FloatArray
    vel_ecef_mps: FloatArray | None
    clock_bias_m: dict[int, float]
    clock_drift_mps: float | None
    pdop: float
    num_sats_used: int
    residual_rms_m: float
    converged: bool
    clock_jump: bool = False


@dataclass(frozen=True)
class SPPEvalSummary:
    """Accuracy summary comparing an SPP trajectory against ground truth ENU."""

    num_matched: int
    rmse_h_m: float
    rmse_3d_m: float
    median_h_m: float
    p95_h_m: float
    max_h_m: float
    passed_3m_gate: bool


def _match_satellites(
    epoch: GnssEpoch, ephem_records: list[EphemerisRecord]
) -> list[tuple[RawSatObs, EphemerisRecord]]:
    """Pair observations in ``epoch`` with their closest valid ephemeris."""
    t_rx = epoch.gps_time_s
    pairs: list[tuple[RawSatObs, EphemerisRecord]] = []
    for obs in epoch.obs:
        eph = select_ephemeris(ephem_records, obs.sys, obs.prn, t_rx)
        if eph is not None:
            pairs.append((obs, eph))
    return pairs


def _solve_doppler_velocity(
    rx_pos: FloatArray,
    sat_pos_sagnac: list[FloatArray],
    sat_vel: list[FloatArray],
    sat_clk_drift: list[float],
    obs_list: list[RawSatObs],
) -> tuple[FloatArray, float] | tuple[None, None]:
    """Solve WLS receiver velocity and clock drift from L1/E1 Doppler observations."""
    if len(obs_list) < 4:
        return None, None
    valid = [i for i, o in enumerate(obs_list) if abs(o.doppler_hz) > 1e-6]
    if len(valid) < 4:
        return None, None

    h_rows: list[list[float]] = []
    y_rows: list[float] = []
    for i in valid:
        p_s = sat_pos_sagnac[i]
        v_s = sat_vel[i]
        diff = p_s - rx_pos
        rng = float(np.linalg.norm(diff))
        if rng < 1.0:
            continue
        u = diff / rng
        # Measured range rate: rho_dot = -lambda * f_D (SPEC.md §2.2)
        rr_meas = -LAMBDA_L1_M * obs_list[i].doppler_hz
        # Consistent time derivative of Sagnac term (omega_e/c)*(x_s*y_r - y_s*x_r)
        sagnac_sat_part = (OMEGA_E / C_LIGHT) * (v_s[0] * rx_pos[1] - v_s[1] * rx_pos[0])
        sagnac_rx_grad_x = -(OMEGA_E / C_LIGHT) * p_s[1]
        sagnac_rx_grad_y = (OMEGA_E / C_LIGHT) * p_s[0]

        rhs = rr_meas - float(u @ v_s) - sagnac_sat_part + C_LIGHT * sat_clk_drift[i]
        h_rows.append(
            [
                -float(u[0]) + sagnac_rx_grad_x,
                -float(u[1]) + sagnac_rx_grad_y,
                -float(u[2]),
                1.0,
            ]
        )
        y_rows.append(rhs)

    if len(h_rows) < 4:
        return None, None
    h = np.asarray(h_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    sol, _, _, _ = np.linalg.lstsq(h, y, rcond=None)
    return np.asarray(sol[:3], dtype=np.float64), float(sol[3])


def solve_spp_epoch(
    epoch: GnssEpoch,
    ephem_records: list[EphemerisRecord],
    *,
    init_ecef: FloatArray | None = None,
    origin_ecef: FloatArray | None = None,
    min_elevation_deg: float = 10.0,
    apply_tropo: bool = True,
    max_iters: int = 12,
    clock_jump: bool = False,
) -> SPPEpochResult:
    """Solve single-epoch multi-constellation (GPS + Galileo) WLS SPP.

    Parameters
    ----------
    epoch:
        Raw GNSS observation epoch.
    ephem_records:
        Broadcast ephemeris pool from ``parse_rinex3_nav``.
    init_ecef:
        Optional initial ECEF position guess [m]; defaults to Earth center.
    origin_ecef:
        Optional ENU anchor ECEF position [m]; defaults to solved position.
    min_elevation_deg:
        Elevation mask applied once receiver position is above Earth surface.
    apply_tropo:
        Apply Saastamoinen slant tropospheric delay correction when ``True``.
    """
    pairs = _match_satellites(epoch, ephem_records)
    systems = sorted({obs.sys for obs, _ in pairs})
    n_sys = len(systems)
    sys_to_col = {sys_id: 3 + idx for idx, sys_id in enumerate(systems)}
    n_state = 3 + n_sys

    zero_vec = np.zeros(3, dtype=np.float64)
    if len(pairs) < n_state or n_sys == 0:
        return SPPEpochResult(
            unix_time_s=epoch.unix_time_s,
            pos_ecef_m=zero_vec if init_ecef is None else init_ecef.copy(),
            pos_enu_m=zero_vec.copy(),
            vel_ecef_mps=None,
            clock_bias_m={},
            clock_drift_mps=None,
            pdop=float("inf"),
            num_sats_used=0,
            residual_rms_m=float("inf"),
            converged=False,
            clock_jump=clock_jump,
        )

    rx = (
        np.zeros(3, dtype=np.float64)
        if init_ecef is None
        else np.asarray(init_ecef, dtype=np.float64).reshape(3).copy()
    )
    clk_m = np.zeros(n_sys, dtype=np.float64)
    t_rx = epoch.gps_time_s
    min_el_rad = math.radians(min_elevation_deg)
    converged = False
    used_obs: list[RawSatObs] = []
    used_pos: list[FloatArray] = []
    used_vel: list[FloatArray] = []
    used_clk_drift: list[float] = []
    last_h = np.zeros((0, n_state), dtype=np.float64)
    last_res = np.zeros(0, dtype=np.float64)

    for it in range(max_iters):
        rx_norm = float(np.linalg.norm(rx))
        apply_mask = rx_norm > 1.0e6
        alt_m = ecef_to_lla(rx)[2] if apply_mask else 0.0

        h_rows: list[list[float]] = []
        res_rows: list[float] = []
        w_rows: list[float] = []
        cur_obs: list[RawSatObs] = []
        cur_pos: list[FloatArray] = []
        cur_vel: list[FloatArray] = []
        cur_cd: list[float] = []

        for obs, eph in pairs:
            # First-pass transmit time estimate, refined with satellite clock & transit time
            tau = obs.pseudorange_m / C_LIGHT
            t_tx = t_rx - tau
            st = compute_sat_state(eph, t_tx)
            t_tx = t_rx - tau - st.clock_bias_s
            st = compute_sat_state(eph, t_tx)
            if apply_mask:
                tau = float(np.linalg.norm(st.pos_ecef_m - rx)) / C_LIGHT
                t_tx = t_rx - tau - st.clock_bias_s
                st = compute_sat_state(eph, t_tx)
            p_s = sagnac_rotate(st.pos_ecef_m, tau)

            if apply_mask:
                el, _ = sat_el_az(p_s, rx)
                if it >= 1 and el < min_el_rad:
                    continue
                tropo = saastamoinen_tropo_m(el, alt_m) if apply_tropo else 0.0
                sigma = float(elevation_sigma_floor(np.array([el]))[0])
            else:
                tropo = 0.0
                sigma = 2.0

            diff = p_s - rx
            rng = float(np.linalg.norm(diff))
            if rng < 1.0:
                continue
            u = diff / rng
            col = sys_to_col[obs.sys]
            pred = rng + clk_m[col - 3] - C_LIGHT * st.clock_bias_s + tropo
            res = pred - obs.pseudorange_m

            row = [0.0] * n_state
            row[0] = -float(u[0])
            row[1] = -float(u[1])
            row[2] = -float(u[2])
            row[col] = 1.0
            h_rows.append(row)
            res_rows.append(res)
            w_rows.append(1.0 / (sigma * sigma))
            cur_obs.append(obs)
            cur_pos.append(p_s)
            cur_vel.append(st.vel_ecef_mps)
            cur_cd.append(st.clock_drift_sps)

        # Keep only systems that still have at least one observation after elevation masking
        active_sys_cols = sorted({sys_to_col[o.sys] for o in cur_obs})
        keep_cols = [0, 1, 2, *active_sys_cols]
        if len(h_rows) < len(keep_cols):
            break
        h = np.asarray(h_rows, dtype=np.float64)
        h_act = h[:, keep_cols]
        res_vec = np.asarray(res_rows, dtype=np.float64)
        w = np.asarray(w_rows, dtype=np.float64)
        normal = (h_act.T * w) @ h_act
        rhs = -(h_act.T * w) @ res_vec

        # Tiny ridge for cold-start numerical conditioning when starting at origin
        reg = 1e-6 if not apply_mask else 1e-12
        try:
            dx_act = np.linalg.solve(normal + reg * np.eye(len(keep_cols)), rhs)
        except np.linalg.LinAlgError:
            break

        dx = np.zeros(n_state, dtype=np.float64)
        dx[keep_cols] = dx_act
        rx = rx + dx[:3]
        clk_m = clk_m + dx[3:]
        used_obs = cur_obs
        used_pos = cur_pos
        used_vel = cur_vel
        used_clk_drift = cur_cd
        last_h = h_act
        last_res = res_vec

        if float(np.linalg.norm(dx[:3])) < 1e-4 and float(np.max(np.abs(dx[3:]))) < 1e-3:
            converged = True
            break

    active_systems = sorted({o.sys for o in used_obs})
    if not used_obs or last_h.shape[0] < (3 + len(active_systems)):
        return SPPEpochResult(
            unix_time_s=epoch.unix_time_s,
            pos_ecef_m=rx,
            pos_enu_m=zero_vec.copy(),
            vel_ecef_mps=None,
            clock_bias_m={},
            clock_drift_mps=None,
            pdop=float("inf"),
            num_sats_used=len(used_obs),
            residual_rms_m=float("inf"),
            converged=False,
            clock_jump=clock_jump,
        )

    # PDOP in local ENU frame
    lat, lon, _ = ecef_to_lla(rx)
    r_ne = rot_enu_to_ecef(lat, lon)
    try:
        q_ecef = np.linalg.inv(last_h.T @ last_h)
        q_enu = r_ne.T @ q_ecef[:3, :3] @ r_ne
        pdop = float(np.sqrt(max(float(np.trace(q_enu)), 0.0)))
    except np.linalg.LinAlgError:
        pdop = float("inf")

    anchor = rx if origin_ecef is None else np.asarray(origin_ecef, dtype=np.float64).reshape(3)
    pos_enu = ecef_to_enu(rx, anchor)
    vel_ecef, clk_drift = _solve_doppler_velocity(rx, used_pos, used_vel, used_clk_drift, used_obs)
    rms = float(np.sqrt(np.mean(np.square(last_res))))
    clk_dict = {sys_id: float(clk_m[sys_to_col[sys_id] - 3]) for sys_id in active_systems}

    return SPPEpochResult(
        unix_time_s=epoch.unix_time_s,
        pos_ecef_m=rx,
        pos_enu_m=pos_enu,
        vel_ecef_mps=vel_ecef,
        clock_bias_m=clk_dict,
        clock_drift_mps=clk_drift,
        pdop=pdop,
        num_sats_used=len(used_obs),
        residual_rms_m=rms,
        converged=converged,
        clock_jump=clock_jump,
    )


def solve_spp_sequence(
    epochs: list[GnssEpoch],
    ephem_records: list[EphemerisRecord],
    *,
    origin_ecef: FloatArray | None = None,
    min_elevation_deg: float = 10.0,
    apply_tropo: bool = True,
) -> list[SPPEpochResult]:
    """Run WLS SPP across a sequence of epochs, warm-starting and flagging clock jumps."""
    jump_indices = {ev.epoch_index for ev in detect_clock_jumps(epochs)}
    results: list[SPPEpochResult] = []
    init_ecef: FloatArray | None = None
    anchor = origin_ecef

    for idx, epoch in enumerate(epochs):
        res = solve_spp_epoch(
            epoch,
            ephem_records,
            init_ecef=init_ecef,
            origin_ecef=anchor,
            min_elevation_deg=min_elevation_deg,
            apply_tropo=apply_tropo,
            clock_jump=(idx in jump_indices),
        )
        if res.converged:
            init_ecef = res.pos_ecef_m
            if anchor is None:
                anchor = res.pos_ecef_m
                res = SPPEpochResult(
                    unix_time_s=res.unix_time_s,
                    pos_ecef_m=res.pos_ecef_m,
                    pos_enu_m=ecef_to_enu(res.pos_ecef_m, anchor),
                    vel_ecef_mps=res.vel_ecef_mps,
                    clock_bias_m=res.clock_bias_m,
                    clock_drift_mps=res.clock_drift_mps,
                    pdop=res.pdop,
                    num_sats_used=res.num_sats_used,
                    residual_rms_m=res.residual_rms_m,
                    converged=res.converged,
                    clock_jump=res.clock_jump,
                )
        results.append(res)
    return results


def evaluate_spp_trajectory(
    results: list[SPPEpochResult],
    gt_timestamps_s: FloatArray,
    gt_enu: FloatArray,
    *,
    max_time_diff_s: float = 0.05,
    gate_threshold_m: float = 3.0,
) -> SPPEvalSummary:
    """Compare SPP ENU positions against ground truth via nearest-timestamp matching."""
    gt_t = np.asarray(gt_timestamps_s, dtype=np.float64).reshape(-1)
    gt_p = np.asarray(gt_enu, dtype=np.float64)
    if gt_t.size == 0:
        return SPPEvalSummary(
            num_matched=0,
            rmse_h_m=float("inf"),
            rmse_3d_m=float("inf"),
            median_h_m=float("inf"),
            p95_h_m=float("inf"),
            max_h_m=float("inf"),
            passed_3m_gate=False,
        )

    errs_h: list[float] = []
    errs_3d: list[float] = []
    for res in results:
        if not res.converged:
            continue
        idx = int(np.argmin(np.abs(gt_t - res.unix_time_s)))
        if abs(float(gt_t[idx]) - res.unix_time_s) > max_time_diff_s:
            continue
        diff = res.pos_enu_m - gt_p[idx]
        errs_h.append(float(np.hypot(diff[0], diff[1])))
        errs_3d.append(float(np.linalg.norm(diff)))

    if not errs_h:
        return SPPEvalSummary(
            num_matched=0,
            rmse_h_m=float("inf"),
            rmse_3d_m=float("inf"),
            median_h_m=float("inf"),
            p95_h_m=float("inf"),
            max_h_m=float("inf"),
            passed_3m_gate=False,
        )

    eh = np.asarray(errs_h, dtype=np.float64)
    e3 = np.asarray(errs_3d, dtype=np.float64)
    rmse_h = float(np.sqrt(np.mean(np.square(eh))))
    rmse_3d = float(np.sqrt(np.mean(np.square(e3))))
    return SPPEvalSummary(
        num_matched=int(eh.size),
        rmse_h_m=rmse_h,
        rmse_3d_m=rmse_3d,
        median_h_m=float(np.median(eh)),
        p95_h_m=float(np.percentile(eh, 95)),
        max_h_m=float(np.max(eh)),
        passed_3m_gate=bool(rmse_h < gate_threshold_m),
    )
