"""Woodbury solution-separation downdating and radial ARAIM protection levels.

Follows Blanch et al. (2015) and Hu et al. (2026, arXiv:2610.32259), with the
SPEC.md errata fixes:
  - Joint (position, clock) covariance downdating (never position-only).
  - Exact residual sign convention ``e = h(x_hat) - z``.
  - Radial horizontal composition ``HPL = hypot(PL_E, PL_N)``.
  - Explicit nominal bias projection ``b_{k,q} = sum |(S_pos^(k))_{q,i}| b_nom,i``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from fgo_integrity.clamping import clamp_conformal_scale

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ARAIMConfig:
    """Integrity risk budget and monitoring thresholds (illustrative, non-certified)."""

    phmi_h: float = 1e-5
    phmi_v: float = 1e-5
    p_fa_h: float = 1e-3
    p_fa_v: float = 1e-3
    p_sat_default: float = 1e-5
    p_thres: float = 4e-6
    b_nom_m: float = 0.75
    al_h_m: float = 3.0
    al_v_m: float = 5.0
    conformal_scale: float = 1.0
    min_spd_eig: float = 1e-9
    max_bisect_iters: int = 80
    pl_max_m: float = 200.0


@dataclass(frozen=True)
class ARAIMResult:
    """Per-epoch solution-separation ARAIM output."""

    hpl: float
    vpl: float
    pl_e: float
    pl_n: float
    pl_u: float
    hpl_unscaled: float
    ss_ratios: FloatArray
    worst_idx: int
    alarm: bool
    available: bool
    p_nm: float
    delta_enu: FloatArray
    sigma_ss_enu: FloatArray


def woodbury_downdate(
    P0: FloatArray,
    H_sub: FloatArray,
    R_sub: FloatArray,
    residual_sub: FloatArray,
    *,
    min_spd_eig: float = 1e-9,
) -> tuple[FloatArray, FloatArray, bool]:
    """Compute subset posterior covariance and mean shift by Woodbury downdate.

    Given full-set linearized posterior ``P0`` and residual convention
    ``e = h(x_hat) - z``, removing measurement rows ``(H_sub, R_sub, e_sub)``
    yields:
        S     = R_sub - H_sub P0 H_sub^T
        P_sub = P0 + P0 H_sub^T S^{-1} H_sub P0
        dx    = +P_sub H_sub^T R_sub^{-1} e_sub

    Returns
    -------
    P_sub, dx_sub, monitorable:
        Subset covariance, state mean shift ``x_sub - x_0``, and SPD flag.
    """
    P0_sym = 0.5 * (P0 + P0.T)
    S = R_sub - H_sub @ P0_sym @ H_sub.T
    S = 0.5 * (S + S.T)

    eigs = np.linalg.eigvalsh(S)
    if not np.all(np.isfinite(eigs)) or float(eigs[0]) <= min_spd_eig:
        return P0_sym.copy(), np.zeros(P0.shape[0], dtype=np.float64), False

    HP0 = H_sub @ P0_sym
    S_inv_HP0 = np.linalg.solve(S, HP0)
    P_sub = P0_sym + HP0.T @ S_inv_HP0
    P_sub = 0.5 * (P_sub + P_sub.T)

    R_inv_res = np.linalg.solve(R_sub, residual_sub)
    dx_sub = P_sub @ (H_sub.T @ R_inv_res)
    return P_sub, dx_sub, True


def _tail_q(x: FloatArray | float) -> FloatArray:
    """Evaluate standard normal upper-tail survival function ``Q(x) = 1 - Phi(x)``."""
    return np.asarray(norm.sf(x), dtype=np.float64)


def solve_axis_pl(
    sigma_0: float,
    b_0: float,
    sigma_k: FloatArray,
    b_k: FloatArray,
    t_k: FloatArray,
    p_fault_k: FloatArray,
    phmi_axis: float,
    *,
    max_iters: int = 80,
    pl_max_m: float = 200.0,
) -> float:
    """Solve the 1D Blanch et al. (2015) ARAIM protection-level equation via bisection."""

    def risk(pl: float) -> float:
        r0 = float(2.0 * _tail_q((pl - b_0) / max(sigma_0, 1e-12)))
        if sigma_k.size == 0:
            return r0
        rk = np.sum(p_fault_k * _tail_q((pl - t_k - b_k) / np.maximum(sigma_k, 1e-12)))
        return float(r0 + rk)

    lo = 0.0
    hi = max(pl_max_m, b_0 + 10.0 * sigma_0)
    while risk(hi) > phmi_axis and hi < 1e4:
        hi *= 2.0

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if risk(mid) > phmi_axis:
            lo = mid
        else:
            hi = mid
    return hi


def compute_araim_pl(
    P0_joint: FloatArray,
    H_all: FloatArray,
    sigmas: FloatArray,
    residuals: FloatArray,
    p_faults: FloatArray | None = None,
    *,
    cfg: ARAIMConfig | None = None,
    R_body_to_enu: FloatArray | None = None,
    b_nom_vec: FloatArray | None = None,
) -> ARAIMResult:
    """Evaluate single-satellite fault hypotheses and radial ARAIM HPL/VPL.

    Assumes the first 3 dimensions of ``P0_joint`` are the translation tangent
    coordinates (body frame if ``R_body_to_enu`` is provided, ENU if ``None``).
    The remaining dimensions hold receiver clock bias(es) / auxiliary states.
    """
    c = cfg if cfg is not None else ARAIMConfig()
    m = H_all.shape[0]
    rot = np.eye(3, dtype=np.float64) if R_body_to_enu is None else R_body_to_enu
    pf = (
        np.full(m, c.p_sat_default, dtype=np.float64)
        if p_faults is None
        else np.asarray(p_faults, dtype=np.float64)
    )
    bnom = (
        np.full(m, c.b_nom_m, dtype=np.float64)
        if b_nom_vec is None
        else np.asarray(b_nom_vec, dtype=np.float64)
    )

    if m < 4:
        return ARAIMResult(
            hpl=c.pl_max_m,
            vpl=c.pl_max_m,
            pl_e=c.pl_max_m,
            pl_n=c.pl_max_m,
            pl_u=c.pl_max_m,
            hpl_unscaled=c.pl_max_m,
            ss_ratios=np.zeros(m, dtype=np.float64),
            worst_idx=-1,
            alarm=False,
            available=False,
            p_nm=1.0,
            delta_enu=np.zeros((m, 3), dtype=np.float64),
            sigma_ss_enu=np.zeros((m, 3), dtype=np.float64),
        )

    inv_r_diag = 1.0 / np.square(np.maximum(sigmas, 1e-6))
    R_inv_mat = np.diag(inv_r_diag)

    # All-in-view ENU position covariance & nominal bias projection
    P0_pos_enu = rot @ P0_joint[:3, :3] @ rot.T
    sigma_0 = np.sqrt(np.maximum(np.diag(P0_pos_enu), 1e-12))
    S0_pos = rot @ (P0_joint[:3, :] @ (H_all.T * inv_r_diag))
    b_0 = np.abs(S0_pos) @ bnom

    k_fa_h = float(norm.isf(c.p_fa_h / (4.0 * m)))  # two-sided E and N
    k_fa_v = float(norm.isf(c.p_fa_v / (2.0 * m)))  # two-sided U
    k_fa = np.array([k_fa_h, k_fa_h, k_fa_v], dtype=np.float64)

    sigma_k_list: list[FloatArray] = []
    b_k_list: list[FloatArray] = []
    t_k_list: list[FloatArray] = []
    pf_k_list: list[float] = []
    ss_ratios = np.zeros(m, dtype=np.float64)
    delta_enu = np.zeros((m, 3), dtype=np.float64)
    sigma_ss_enu = np.zeros((m, 3), dtype=np.float64)
    monitorable_count = 0
    p_nm = 0.0

    for i in range(m):
        H_sub = H_all[i : i + 1, :]
        R_sub = np.array([[sigmas[i] ** 2]], dtype=np.float64)
        e_sub = np.array([residuals[i]], dtype=np.float64)
        P_sub, dx_sub, ok = woodbury_downdate(
            P0_joint, H_sub, R_sub, e_sub, min_spd_eig=c.min_spd_eig
        )
        if not ok:
            p_nm += float(pf[i])
            continue

        monitorable_count += 1
        dP_pos = rot @ (P_sub[:3, :3] - P0_joint[:3, :3]) @ rot.T
        sig_ss = np.sqrt(np.maximum(np.diag(dP_pos), 1e-12))
        dx_e = rot @ dx_sub[:3]
        delta_enu[i] = dx_e
        sigma_ss_enu[i] = sig_ss

        t_vec = k_fa * sig_ss
        ratios = np.abs(dx_e) / np.maximum(t_vec, 1e-9)
        ss_ratios[i] = float(np.max(ratios))

        P_sub_pos = rot @ P_sub[:3, :3] @ rot.T
        sig_k = np.sqrt(np.maximum(np.diag(P_sub_pos), 1e-12))

        mask = np.ones(m, dtype=bool)
        mask[i] = False
        S_sub_pos = rot @ (P_sub[:3, :] @ (H_all[mask].T @ R_inv_mat[np.ix_(mask, mask)]))
        b_k = np.abs(S_sub_pos) @ bnom[mask]

        sigma_k_list.append(sig_k)
        b_k_list.append(b_k)
        t_k_list.append(t_vec)
        pf_k_list.append(float(pf[i]))

    if monitorable_count == 0:
        return ARAIMResult(
            hpl=c.pl_max_m,
            vpl=c.pl_max_m,
            pl_e=c.pl_max_m,
            pl_n=c.pl_max_m,
            pl_u=c.pl_max_m,
            hpl_unscaled=c.pl_max_m,
            ss_ratios=ss_ratios,
            worst_idx=-1,
            alarm=False,
            available=False,
            p_nm=1.0,
            delta_enu=delta_enu,
            sigma_ss_enu=sigma_ss_enu,
        )

    # Second-order unmonitored pair fault mass approximation
    for i in range(m):
        for j in range(i + 1, m):
            p_nm += float(pf[i] * pf[j])

    total_phmi = c.phmi_h + c.phmi_v
    nm_factor = max(0.05, 1.0 - min(p_nm, 0.95 * total_phmi) / total_phmi)
    phmi_axis = np.array([0.5 * c.phmi_h, 0.5 * c.phmi_h, c.phmi_v], dtype=np.float64) * nm_factor

    sigma_k_arr = np.vstack(sigma_k_list)
    b_k_arr = np.vstack(b_k_list)
    t_k_arr = np.vstack(t_k_list)
    pf_k_arr = np.asarray(pf_k_list, dtype=np.float64)

    pl_axes = np.zeros(3, dtype=np.float64)
    for q in range(3):
        pl_axes[q] = solve_axis_pl(
            float(sigma_0[q]),
            float(b_0[q]),
            sigma_k_arr[:, q],
            b_k_arr[:, q],
            t_k_arr[:, q],
            pf_k_arr,
            float(phmi_axis[q]),
            max_iters=c.max_bisect_iters,
            pl_max_m=c.pl_max_m,
        )

    # Radial horizontal composition (ERRATA Fix #4 — never max(PL_E, PL_N))
    hpl_raw = float(np.hypot(pl_axes[0], pl_axes[1]))
    scale = clamp_conformal_scale(c.conformal_scale)
    hpl = hpl_raw * scale
    vpl = float(pl_axes[2]) * scale

    worst_idx = int(np.argmax(ss_ratios))
    alarm = bool(ss_ratios[worst_idx] > 1.0)
    available = bool(hpl <= c.al_h_m and vpl <= c.al_v_m)

    return ARAIMResult(
        hpl=hpl,
        vpl=vpl,
        pl_e=float(pl_axes[0]) * scale,
        pl_n=float(pl_axes[1]) * scale,
        pl_u=float(pl_axes[2]) * scale,
        hpl_unscaled=hpl_raw,
        ss_ratios=ss_ratios,
        worst_idx=worst_idx,
        alarm=alarm,
        available=available,
        p_nm=p_nm,
        delta_enu=delta_enu,
        sigma_ss_enu=sigma_ss_enu,
    )
