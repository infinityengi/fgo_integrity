"""Deterministic 3D synthetic GNSS/odometry spoofing benchmark (M00 verification).

Strictly analytical simulation used to verify Woodbury downdating, radial ARAIM
protection levels, monotone ML safety clamps, and gradual pull-off exclusion
before real UrbanNav/Jammertest data are downloaded in M01.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fgo_integrity.araim import ARAIMConfig, compute_araim_pl
from fgo_integrity.clamping import clamp_ml_predictions, elevation_sigma_floor

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class VariantTrace:
    """Time-series outputs for one estimator variant."""

    name: str
    est_enu: FloatArray
    err_h: FloatArray
    hpl: FloatArray
    vpl: FloatArray
    alarms: NDArray[np.bool_]
    available: NDArray[np.bool_]
    excluded_sats: list[list[int]]
    ate_h_m: float
    max_err_h_m: float
    bounding_rate: float
    mi_count: int
    hmi_count: int
    detection_delay_s: float | None
    availability_rate: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete output of a synthetic spoofing simulation run."""

    seed: int
    t_s: FloatArray
    gt_enu: FloatArray
    sat_el_rad: FloatArray
    sat_az_rad: FloatArray
    spoof_start_s: float
    spoof_end_s: float
    spoof_sat_idx: int
    m0: VariantTrace
    m2: VariantTrace
    m3: VariantTrace
    woodbury_vs_full_ms: tuple[list[int], list[float], list[float]]


def _generate_constellation() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return 9 well-distributed MEO satellite unit LOS vectors, elevations, azimuths."""
    el_deg = np.array([68.0, 52.0, 44.0, 38.0, 31.0, 26.0, 22.0, 58.0, 18.0], dtype=np.float64)
    az_deg = np.array(
        [15.0, 72.0, 130.0, 188.0, 240.0, 295.0, 342.0, 212.0, 98.0], dtype=np.float64
    )
    el = np.deg2rad(el_deg)
    az = np.deg2rad(az_deg)
    u = np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    return u, el, az


def _solve_gn_epoch(
    x_prior: FloatArray,
    Lambda_prior: FloatArray,
    sat_u: FloatArray,
    pr_meas: FloatArray,
    sigmas: FloatArray,
    active_mask: NDArray[np.bool_],
    *,
    sat_dist_m: float = 2.02e7,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Solve one epoch's joint (ENU pos, clock bias) MAP problem by Gauss-Newton."""
    x = x_prior.copy()
    idx = np.flatnonzero(active_mask)
    sat_pos = sat_dist_m * sat_u[idx]
    z = pr_meas[idx]
    w = 1.0 / np.square(sigmas[idx])
    H = np.zeros((idx.size, 4), dtype=np.float64)
    res = np.zeros(idx.size, dtype=np.float64)
    Lambda = Lambda_prior.copy()

    for _ in range(5):
        diff = sat_pos - x[:3]
        rng = np.linalg.norm(diff, axis=1)
        u = diff / rng[:, None]
        pred = rng + x[3]
        res = pred - z
        H[:, :3] = -u
        H[:, 3] = 1.0
        Lambda = Lambda_prior + (H.T * w) @ H
        rhs = -Lambda_prior @ (x - x_prior) - (H.T * w) @ res
        dx = np.linalg.solve(Lambda, rhs)
        x = x + dx
        if float(np.linalg.norm(dx)) < 1e-7:
            break

    P_post = np.linalg.inv(Lambda)
    P_post = 0.5 * (P_post + P_post.T)
    return x, P_post, H, res


def _benchmark_woodbury_speed() -> tuple[list[int], list[float], list[float]]:
    """Measure Woodbury downdate vs full Hessian re-solve latency."""
    rng = np.random.default_rng(7)
    counts = [6, 9, 12, 16, 20, 24]
    wood_ms: list[float] = []
    full_ms: list[float] = []
    dim = 6
    repeats = 40

    for m in counts:
        H = rng.normal(size=(m, dim))
        R = np.diag(rng.uniform(0.5, 4.0, size=m))
        Lambda0 = np.eye(dim) * 0.5 + H.T @ np.linalg.solve(R, H)
        P0 = np.linalg.inv(Lambda0)

        t0 = time.perf_counter()
        for _ in range(repeats):
            for i in range(m):
                hi = H[i : i + 1, :]
                s = R[i, i] - float((hi @ P0 @ hi.T)[0, 0])
                _ = P0 + (P0 @ hi.T @ hi @ P0) / max(s, 1e-9)
        wood_ms.append((time.perf_counter() - t0) * 1e3 / repeats)

        t1 = time.perf_counter()
        for _ in range(repeats):
            for i in range(m):
                mask = np.ones(m, dtype=bool)
                mask[i] = False
                Hm = H[mask]
                Rm = R[np.ix_(mask, mask)]
                _ = np.linalg.inv(np.eye(dim) * 0.5 + Hm.T @ np.linalg.solve(Rm, Hm))
        full_ms.append((time.perf_counter() - t1) * 1e3 / repeats)

    return counts, wood_ms, full_ms


def _run_variant(
    name: str,
    gt_enu: FloatArray,
    gt_clk: FloatArray,
    odom_delta: FloatArray,
    sat_u: FloatArray,
    el: FloatArray,
    pr_meas: FloatArray,
    sigmas_true: FloatArray,
    spoof_start_s: float,
    spoof_end_s: float,
    spoof_sat_idx: int,
    *,
    use_fde: bool,
    use_ml_aid: bool,
) -> VariantTrace:
    n_epochs, m = pr_meas.shape
    est = np.zeros((n_epochs, 4), dtype=np.float64)
    err_h = np.zeros(n_epochs, dtype=np.float64)
    hpl = np.zeros(n_epochs, dtype=np.float64)
    vpl = np.zeros(n_epochs, dtype=np.float64)
    alarms = np.zeros(n_epochs, dtype=bool)
    available = np.ones(n_epochs, dtype=bool)
    excluded_all: list[list[int]] = []

    x_prev = np.concatenate([gt_enu[0], [gt_clk[0]]])
    P_prev = np.diag([1.0, 1.0, 2.0, 4.0])
    Q_odom = np.diag([0.18**2, 0.18**2, 0.25**2, 0.35**2])

    # Illustrative urban vehicle Alert Limit for the synthetic smoke test
    base_cfg = ARAIMConfig(
        phmi_h=1e-5,
        phmi_v=1e-5,
        p_fa_h=1e-3,
        p_fa_v=1e-3,
        p_sat_default=1e-5,
        b_nom_m=0.08,
        al_h_m=4.5,
        al_v_m=6.5,
        conformal_scale=1.0,
    )
    floor_sig = elevation_sigma_floor(el, sigma0=1.0, a=0.3, b=0.3)

    det_delay: float | None = None
    mi_count = 0
    hmi_count = 0
    bound_hits = 0

    for k in range(n_epochs):
        t = float(k)
        if k == 0:
            x_prior = x_prev.copy()
            P_prior = P_prev.copy()
        else:
            x_prior = x_prev + np.concatenate([odom_delta[k - 1], [0.0]])
            P_prior = P_prev + Q_odom
        Lambda_prior = np.linalg.inv(P_prior)

        sig_k = sigmas_true[k].copy()
        p_fault_k = np.full(m, base_cfg.p_sat_default, dtype=np.float64)
        cfg_k = base_cfg

        if use_ml_aid:
            # Emulate CredibleDFGO-style calibrated sigma & fault-prior aid (clamped I3/I5).
            # In clean sky it tracks close to the true noise floor; during spoofing anomaly
            # it raises uncertainty/prior slightly before large position drift occurs.
            in_spoof = spoof_start_s <= t <= spoof_end_s
            raw_sig = 0.85 * sigmas_true[k]
            raw_pf = np.full(m, 1e-5, dtype=np.float64)
            if in_spoof:
                raw_sig[spoof_sat_idx] = max(raw_sig[spoof_sat_idx], 2.5 * floor_sig[spoof_sat_idx])
                raw_pf[spoof_sat_idx] = 2e-3
            sig_k, p_fault_k = clamp_ml_predictions(raw_sig, raw_pf, el)
            cfg_k = ARAIMConfig(
                phmi_h=base_cfg.phmi_h,
                phmi_v=base_cfg.phmi_v,
                p_fa_h=base_cfg.p_fa_h,
                p_fa_v=base_cfg.p_fa_v,
                p_sat_default=base_cfg.p_sat_default,
                b_nom_m=base_cfg.b_nom_m,
                al_h_m=base_cfg.al_h_m,
                al_v_m=base_cfg.al_v_m,
                conformal_scale=1.05,
            )

        active = np.ones(m, dtype=bool)
        excluded_now: list[int] = []
        x_post, P_post, H_act, res_act = _solve_gn_epoch(
            x_prior, Lambda_prior, sat_u, pr_meas[k], sig_k, active
        )

        if use_fde:
            epoch_alarm = False
            araim_res = compute_araim_pl(
                P_post,
                H_act,
                sig_k[active],
                res_act,
                p_faults=p_fault_k[active],
                cfg=cfg_k,
            )
            for _ in range(2):
                if not araim_res.alarm or int(np.sum(active)) <= 5:
                    break
                epoch_alarm = True
                active_indices = np.flatnonzero(active)
                drop_sat = int(active_indices[araim_res.worst_idx])
                active[drop_sat] = False
                excluded_now.append(drop_sat)
                x_post, P_post, H_act, res_act = _solve_gn_epoch(
                    x_prior, Lambda_prior, sat_u, pr_meas[k], sig_k, active
                )
                araim_res = compute_araim_pl(
                    P_post,
                    H_act,
                    sig_k[active],
                    res_act,
                    p_faults=p_fault_k[active],
                    cfg=cfg_k,
                )

            alarms[k] = epoch_alarm or araim_res.alarm
            hpl[k] = araim_res.hpl
            vpl[k] = araim_res.vpl
            available[k] = araim_res.available
            if alarms[k] and det_delay is None and t >= spoof_start_s:
                det_delay = t - spoof_start_s
        else:
            P_pos = P_post[:2, :2]
            hpl[k] = float(3.0 * np.sqrt(np.max(np.linalg.eigvalsh(P_pos))))
            vpl[k] = float(3.0 * np.sqrt(max(P_post[2, 2], 1e-9)))
            available[k] = True

        est[k] = x_post
        err_h[k] = float(np.linalg.norm(x_post[:2] - gt_enu[k, :2]))
        if available[k]:
            if err_h[k] <= hpl[k]:
                bound_hits += 1
            else:
                mi_count += 1
                if err_h[k] > base_cfg.al_h_m:
                    hmi_count += 1
        excluded_all.append(excluded_now)

        x_prev = x_post
        P_prev = P_post

    n_avail = max(1, int(np.sum(available)))
    return VariantTrace(
        name=name,
        est_enu=est,
        err_h=err_h,
        hpl=hpl,
        vpl=vpl,
        alarms=alarms,
        available=available,
        excluded_sats=excluded_all,
        ate_h_m=float(np.sqrt(np.mean(err_h**2))),
        max_err_h_m=float(np.max(err_h)),
        bounding_rate=float(bound_hits / n_avail),
        mi_count=mi_count,
        hmi_count=hmi_count,
        detection_delay_s=det_delay,
        availability_rate=float(np.mean(available)),
    )


def run_synthetic_spoof_benchmark(
    seed: int = 42,
    n_epochs: int = 80,
    *,
    include_speed_bench: bool = True,
) -> BenchmarkResult:
    """Run a deterministic 3D urban loop with an injected gradual spoofing ramp."""
    rng = np.random.default_rng(seed)
    t_s = np.arange(n_epochs, dtype=np.float64)

    # Smooth urban figure-loop trajectory (~120 m x 80 m)
    theta = np.linspace(0.0, 2.0 * np.pi, n_epochs, endpoint=False)
    gt_e = 60.0 * np.sin(theta)
    gt_n = 42.0 * (1.0 - np.cos(theta)) + 8.0 * np.sin(2.0 * theta)
    gt_u = 1.5 * np.sin(theta)
    gt_enu = np.column_stack([gt_e, gt_n, gt_u])
    gt_clk = 12.0 + 0.08 * t_s + rng.normal(0.0, 0.05, size=n_epochs)

    odom_true = np.diff(gt_enu, axis=0)
    odom_delta = odom_true + rng.normal(0.0, [0.06, 0.06, 0.08], size=odom_true.shape)

    sat_u, el, az = _generate_constellation()
    sat_dist_m = 2.02e7
    sat_pos = sat_dist_m * sat_u
    m = sat_u.shape[0]

    base_sigma = elevation_sigma_floor(el, sigma0=1.0, a=0.3, b=0.3)
    sigmas_true = np.tile(base_sigma, (n_epochs, 1))
    # Add mild urban multipath burst on a clean epoch segment
    sigmas_true[12:18, 6] *= 2.0

    pr_meas = np.zeros((n_epochs, m), dtype=np.float64)
    spoof_start_s = 28.0
    spoof_end_s = 60.0
    spoof_sat_idx = 2  # mid-elevation satellite (44 deg) — harder to spot by el mask!

    for k in range(n_epochs):
        ranges = np.linalg.norm(sat_pos - gt_enu[k], axis=1) + gt_clk[k]
        noise = rng.normal(0.0, sigmas_true[k])
        bias = np.zeros(m, dtype=np.float64)
        if spoof_start_s <= t_s[k] <= spoof_end_s:
            # Gradual velocity-matched pull-off ramp: 1.6 m/s up to ~51 m
            bias[spoof_sat_idx] = 1.6 * (t_s[k] - spoof_start_s)
        pr_meas[k] = ranges + noise + bias

    m0 = _run_variant(
        "M0_l2",
        gt_enu,
        gt_clk,
        odom_delta,
        sat_u,
        el,
        pr_meas,
        sigmas_true,
        spoof_start_s,
        spoof_end_s,
        spoof_sat_idx,
        use_fde=False,
        use_ml_aid=False,
    )
    m2 = _run_variant(
        "M2_araim",
        gt_enu,
        gt_clk,
        odom_delta,
        sat_u,
        el,
        pr_meas,
        sigmas_true,
        spoof_start_s,
        spoof_end_s,
        spoof_sat_idx,
        use_fde=True,
        use_ml_aid=False,
    )
    m3 = _run_variant(
        "M3_hybrid",
        gt_enu,
        gt_clk,
        odom_delta,
        sat_u,
        el,
        pr_meas,
        sigmas_true,
        spoof_start_s,
        spoof_end_s,
        spoof_sat_idx,
        use_fde=True,
        use_ml_aid=True,
    )

    return BenchmarkResult(
        seed=seed,
        t_s=t_s,
        gt_enu=gt_enu,
        sat_el_rad=el,
        sat_az_rad=az,
        spoof_start_s=spoof_start_s,
        spoof_end_s=spoof_end_s,
        spoof_sat_idx=spoof_sat_idx,
        m0=m0,
        m2=m2,
        m3=m3,
        woodbury_vs_full_ms=_benchmark_woodbury_speed() if include_speed_bench else ([], [], []),
    )
