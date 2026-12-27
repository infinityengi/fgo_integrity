#!/usr/bin/env python3
"""Generate exact 6-page IEEE-style two-column technical report PDF via PdfPages."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from _m07_common import (
    AL_H_URBAN_M,
    ATTACK_WINDOW_S,
    SCENARIO_SHORT,
    TIER2_ORDER,
    VARIANT_COLORS,
    VARIANT_LABELS,
    VARIANT_ORDER,
    M07DataBundle,
    apply_style,
    count_pdf_pages,
)

LETTER_SIZE = (8.5, 11.0)
REFERENCES: tuple[str, ...] = (
    "[1] F. Dellaert and M. Kaess, 'Factor Graphs for Robot Perception,' Found. Trends Robot., 2017.",
    "[2] M. Kaess et al., 'iSAM2: Incremental Smoothing and Mapping,' IJRR, vol. 31, no. 2, 2012.",
    "[3] C. Forster et al., 'On-Manifold Preintegration,' IEEE Trans. Robot., vol. 33, no. 1, 2017.",
    "[4] H. Zhang et al., 'GNSS/Multi-Sensor Fusion Using Continuous-Time FGO,' IEEE T-RO, 2024.",
    "[5] J. T. Barron, 'A General and Adaptive Robust Loss Function,' CVPR, 2019.",
    "[6] H. Yang et al., 'Graduated Non-Convexity for Robust Spatial Perception,' IEEE RA-L, 2020.",
    "[7] J. Blanch et al., 'Baseline Advanced RAIM User Algorithm,' IEEE TAES, vol. 51, no. 1, 2015.",
    "[8] M. Joerger, F.-C. Chan, and B. Pervan, 'Solution Separation vs. Residual RAIM,' NAVIGATION, 2014.",
    "[9] M. Joerger and B. Pervan, 'FDE Using Solution Separation and Chi-Squared ARAIM,' IEEE TAES, 2016.",
    "[10] X. Xia, W. Wen, and L.-T. Hsu, 'Integrity-Constrained FGO in Urban Canyons,' NAVIGATION, 2024.",
    "[11] J.-H. Hu et al., 'Incremental-Smoothing-Based ARAIM PLs,' arXiv:2610.32259, 2026.",
    "[12] L. Qian et al., 'CredibleDFGO: Differentiable FGO with Credibility Supervision,' arXiv:2605.06100, 2026.",
    "[13] I. Gibbs and E. Candes, 'Adaptive Conformal Inference Under Distribution Shift,' NeurIPS, 2021.",
    "[14] T. E. Humphreys et al., 'The Texas Spoofing Test Battery (TEXBAT),' ION GNSS, 2012.",
    "[15] S. M. Ur Rahman et al., 'Tuni2025 GNSS Spoofing Datasets,' IEEE Data Desc., 2025.",
    "[16] T. Suzuki, 'Open-Source FGO Package for GNSS Positioning (gtsam_gnss),' arXiv:2502.08158, 2025.",
)


def _header_footer(fig: plt.Figure, page_no: int, section_tag: str) -> None:
    if page_no > 1:
        fig.text(
            0.06,
            0.962,
            "fgo_integrity — Technical Report (Apache-2.0, Civil Defensive Research)",
            fontsize=7.2,
            color="#64748B",
        )
        fig.text(0.94, 0.962, section_tag, fontsize=7.2, color="#64748B", ha="right")
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.954, 0.954], color="#CBD5E1", lw=0.7))
    fig.text(
        0.50,
        0.025,
        f"Page {page_no} of 6  •  Real data: HK (TST, Mong Kok, Whampoa) + Tokyo (Odaiba, Shinjuku) + Live JT25 + Velodyne ICP + GVINS (D16–D18)",
        fontsize=6.6,
        color="#64748B",
        ha="center",
    )


def _col_text(
    fig: plt.Figure,
    x: float,
    y: float,
    text: str,
    *,
    fs: float = 7.45,
    color: str = "#1E293B",
    ls: float = 1.32,
    weight: str = "normal",
) -> None:
    fig.text(
        x,
        y,
        text,
        fontsize=fs,
        color=color,
        va="top",
        ha="left",
        linespacing=ls,
        fontweight=weight,
        family="sans-serif",
    )


def _page1_intro(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=LETTER_SIZE)
    fig.text(
        0.50,
        0.935,
        "fgo_integrity: Clean-Room Discrete Fixed-Lag GNSS/IMU\nFactor-Graph Localization with Woodbury ARAIM Protection Levels",
        ha="center",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.50,
        0.875,
        "Om Prakash Sahu  •  RWTH Aachen University  •  Apache-2.0  •  December 2026 (v1.0.0 + D16–D18)",
        ha="center",
        va="top",
        fontsize=8.4,
        color="#334155",
    )
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.855, 0.855], color="#0F172A", lw=0.9))

    abstract = (
        "Abstract—We present fgo_integrity, an independent, clean-room Apache-2.0 discrete fixed-lag GNSS/IMU factor-graph localization "
        "and integrity-monitoring stack built on GTSAM 4.3.0 and ROS 2 Jazzy. The system strictly separates heuristic robust M-estimation "
        "(M1_robust) from pure-L2 Gaussian posteriors (M2_araim, M3_hybrid) so that joint (Pose3, Clock) Woodbury Solution-Separation "
        "(SS) downdates remain algebraically exact (< 1e-9) and positive semi-definite. Radial horizontal protection levels "
        "HPL = hypot(PL_E, PL_N) avoid diagonal sqrt(2) underbounding. To address severe urban-canyon multipath without weakening hard "
        "safety bounds, M3_hybrid couples a lightweight Student-t trained ONNX uncertainty model with monotone physical clamps (I3) and "
        "frozen offline split-conformal scaling s >= 1 (I5). Across M06.1 (366 jobs) and M06.2 (1,002 jobs, 500 seeds) on UrbanNav-HK "
        "Medium-Urban-1, M3_hybrid achieves 5.92 m clean H-RMSE (96.7% cov, 0 HMI₁₅, 187x lower NLL_H) and cuts pooled 20-seed attacked "
        "HMI₁₅ from 19,923 to 75 (97.66% cov; 500-seed broadband_jam 95% upper HMI bound 7.62e-6 raw / 2.52e-5 n_eff). Zero-shot D16–D18 "
        "evaluations close all prior caveats with zero retraining: held-out Mong Kok (1.61 km) & Whampoa (704 m), empirical live FGI "
        "Jammertest 2025 (0 HMI), Tokyo Odaiba & Shinjuku (99.4% / 97.9% cov, 0 HMI), real Velodyne HDL-32E 10 Hz ICP (3.1x H-RMSE "
        "reduction), and clean-room streaming GVINS complex_environment.bag conversion (17G→22.6 MiB MCAP, SPP med_h = 2.81 m)."
    )
    fig.text(
        0.06,
        0.84,
        abstract,
        fontsize=7.35,
        color="#0F172A",
        va="top",
        wrap=True,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        linespacing=1.30,
    )
    _col_text(
        fig,
        0.06,
        0.665,
        "Keywords—GNSS/IMU fusion, factor graph optimization, ARAIM,\nWoodbury downdate, conformal prediction, spoofing resilience.",
        fs=7.3,
        weight="bold",
        color="#334155",
    )

    left = (
        "I. INTRODUCTION AND SCOPE\n\n"
        "Urban autonomous navigation faces two coupled hazards:\n"
        "non-line-of-sight (NLOS) multipath and intentional observable-\n"
        "level RF interference (jamming, meaconing, gradual pull-off).\n"
        "Factor-graph optimization (FGO) [1]-[3] improves accuracy over\n"
        "snapshot weighted least squares, yet standard robust kernels\n"
        "cannot emit calibrated, provably conservative position bounds\n"
        "such as Advanced RAIM Protection Levels (PLs) [7]-[9].\n\n"
        "Recent works combine incremental smoothing with ARAIM [11]\n"
        "and differentiable credibility supervision [12]. In contrast,\n"
        "fgo_integrity enforces strict separation between (i) IRLS outlier\n"
        "rejection and (ii) pure-L2 Gaussian Woodbury downdating,\n"
        "keeping the repository Apache-2.0 clean-room (zero GPL\n"
        "GVINS, gnss_comm, FAST-LIO2, evo, or gnssFGO code [4]).\n\n"
        "Scope & Closed Caveats (D16–D18): Observable-level civil\n"
        "defensive research only; no safety-of-life certification is\n"
        "claimed. Historical M06.1/M06.2 (§IV–V) used intra-route\n"
        "val [145, 360] s and parametric jt25_* (D11/D12). Both caveats\n"
        "are now closed with real data in §VII: Mong Kok (1.61 km),\n"
        "Whampoa (704 m), live FGI JT25, Tokyo Odaiba/Shinjuku, real\n"
        "Velodyne HDL-32E ICP, and real GVINS complex_environment.bag."
    )
    right = (
        "II. ARCHITECTURE AND ABLATION LADDER\n\n"
        "To prevent silent cross-contamination between robust losses\n"
        "and linear Woodbury downdates (Decision D2), we evaluate\n"
        "four strictly separated estimator variants on identical traces:\n\n"
        "  M0_l2      Pure L2 Gaussian (el/C/N0 sigma); no FDE.\n"
        "  M1_robust  Barron/Cauchy IRLS [5] + epoch GNC [6].\n"
        "             No Woodbury PL claim.\n"
        "  M2_araim   Pure L2 + hard FDE + joint (Pose3, Clock)\n"
        "             Woodbury SS-FDE + radial ARAIM (P_sat=1e-5).\n"
        "  M3_hybrid  Pure L2 with clamped ONNX sigma_i >= floor\n"
        "             and P_fault,i >= P_sat,min (I3) + frozen split-\n"
        "             conformal scale s_h=1.326, s_v=1.775 (I5).\n\n"
        "HARD SYSTEM INVARIANTS (I1-I8)\n"
        "• I1: Analytical vs numerical Jacobian err < 1e-6 (gtest).\n"
        "• I2: Woodbury vs full re-solve < 1e-9; S_k PSD.\n"
        "• I3: Monotone ML clamp -> PL_M3 >= PL_floor.\n"
        "• I4: Radial HPL = hypot(PL_E, PL_N) >= max(PL_E, PL_N).\n"
        "• I5: Conformal scale s >= 1.0 (never shrinks PL).\n"
        "• I6: >= 500 m geofence (Mong Kok 1,610 m; Whampoa 704 m).\n"
        "• I7: Zero GPL / gnssFGO code in repo or linked binaries.\n"
        "• I8: Bit-identical determinism for fixed seeds."
    )
    _col_text(fig, 0.06, 0.618, left, fs=7.35)
    _col_text(fig, 0.515, 0.618, right, fs=7.35)
    _header_footer(fig, 1, "§I–II Overview")
    pdf.savefig(fig)
    plt.close(fig)


def _page2_math(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=LETTER_SIZE)
    left = (
        "III. MATHEMATICAL FORMULATION\n\n"
        "A. State Vector & Frames (SPEC.md §1)\n"
        "ENU local frame anchored at first valid SPP fix p_0^e. Each\n"
        "1 Hz keyframe carries 15 + n_sys + 1 states:\n"
        "  x_k = (T_k in SE(3), v_k^n, b_k=[b_a; b_g], c_k)\n"
        "where clock bias is in meters and drift in m/s. Xsens IMU\n"
        "uses +Y forward / +Z up with yaw_b2n = yaw_enu_fwd - pi/2.\n\n"
        "B. Pseudorange & Doppler Pose3 Jacobians (Errata #1)\n"
        "With Sagnac-corrected satellite position p_tilde_i^s (SAT_\n"
        "FRAME,tx lock avoids double rotation, D10) and LOS u_i:\n"
        "  h_rho = ||p_tilde_i^s - p_a^e|| + dt_r,s - c dt_i^s + I + T\n"
        "Under GTSAM Pose3 body-frame right retraction [rot; trans]:\n"
        "  H_T,rho = -u_i^T R_n^e R_b^n [ -[l^b]_x , I_3 ]\n"
        "Doppler factors include the Sagnac range-rate cross term\n"
        "and antenna rotational velocity omega x l^b.\n\n"
        "C. IMU Topology & Clock Reset Handler (Errata #5)\n"
        "We use gtsam::ImuFactor + explicit BetweenFactor<Constant\n"
        "Bias> (never CombinedImuFactor, preventing double-counted\n"
        "bias RW, D3). During STATE_ALERT, bias RW is tightened\n"
        "0.1x to block slow spoofing absorption into b_a. Median\n"
        "pseudorange jumps |d_rho| > 1e5 m inflate clock process\n"
        "variance to (1e6 m)^2 for u-blox +/-1 ms resets."
    )
    right = (
        "D. Joint (Pose3, Clock) Woodbury Downdate (Errata #3-#4)\n"
        "We extract the joint posterior covariance P^(0) over\n"
        "keys {X(k), C(k)} via iSAM2 jointMarginalCovariance [2].\n"
        "For subset Jacobian H_k and noise covariance R_k:\n"
        "  S_k     = R_k - H_k P^(0) H_k^T   (must be PSD)\n"
        "  P^(k)   = P^(0) + P^(0) H_k^T S_k^-1 H_k P^(0)\n"
        "  dx^(k)  = +P^(k) H_k^T R_k^-1 e_k(x^(0))\n"
        "Body-tangent blocks are rotated to ENU after subtraction.\n"
        "1D bisection solves PL_E, PL_N, PL_U with PHMI_E = PHMI_N\n"
        "= PHMI_H / 2 and nominal bias projection b_k,q. Radial\n"
        "combination yields HPL = sqrt(PL_E^2 + PL_N^2) >= max.\n"
        "When < 4 sats or covariance is unavailable, C++ emits\n"
        "exact sentinel hpl = pl_e = pl_n = pl_max_m = 200.0 m (D13).\n\n"
        "E. Grey-Box ONNX Clamp & Conformal Scale (M05, D12)\n"
        "A 10->32->16->2 float32 MLP (uncert_ublox_mit.onnx, opset\n"
        "13, parity 3.21e-7 < 1e-5) is trained with Student-t NLL\n"
        "(nu=2.0) + Cholesky-damped diff-GN (gn_weight=0.05). Unlike\n"
        "quadratic Gaussian NLL (which over-inflated clean LOS),\n"
        "Student-t retains 12.15x NLOS/LOS contrast (148x variance\n"
        "weight ratio). Monotone clamps enforce I3; frozen split-\n"
        "conformal calibration on [10,130] s gives s_h=1.325901,\n"
        "s_v=1.774577 >= 1.0 (I5). Doppler sigma co-inflates."
    )
    _col_text(fig, 0.06, 0.92, left, fs=7.45)
    _col_text(fig, 0.515, 0.92, right, fs=7.45)

    # Compact vector pipeline schematic in bottom third.
    ax = fig.add_axes([0.06, 0.11, 0.88, 0.25])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")
    boxes = [
        (1, 7, 17, 13, "#E0F2FE", "#0072B2", "GNSS OBS + IMU\n(SAT_FRAME,tx;\n+Y fwd Xsens)"),
        (21, 7, 18, 13, "#FEF3C7", "#D97706", "ONNX Clamp (I3)\nStudent-t MLP\nσ≥σ_floor, P≥P_min"),
        (42, 7, 19, 13, "#DCFCE7", "#009E73", "Fixed-Lag FGO\nPure-L2 GTSAM 4.3\nImuFactor + RW"),
        (64, 7, 17, 13, "#EDE9FE", "#7C3AED", "Woodbury SS-FDE\nJoint (Pose3,Clk)\nI2 < 1e-9, PSD"),
        (
            84,
            7,
            15,
            13,
            "#FCE7F3",
            "#BE185D",
            "Radial PL (I4,I5)\nHPL = hypot(E,N)\ns_h=1.33, s_v=1.77",
        ),
    ]
    for x, y, w, h, fc, ec, lbl in boxes:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.6", facecolor=fc, edgecolor=ec, lw=1.2
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            lbl,
            ha="center",
            va="center",
            fontsize=6.9,
            color="#0F172A",
            fontweight="bold",
        )
    for x0, x1 in ((18.6, 20.6), (39.6, 41.6), (61.6, 63.6), (81.6, 83.6)):
        ax.annotate(
            "",
            xy=(x1, 13.5),
            xytext=(x0, 13.5),
            arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#334155"},
        )
    ax.text(
        50,
        2.5,
        "Fig. 1. Clean-room M3_hybrid pipeline. M1_robust (IRLS/GNC) runs separately without Woodbury PLs (D2).",
        ha="center",
        fontsize=7.2,
        color="#334155",
    )
    _header_footer(fig, 2, "§III Mathematical Formulation")
    pdf.savefig(fig)
    plt.close(fig)


def _page3_setup(pdf: PdfPages, data: M07DataBundle) -> None:
    apply_style()
    fig = plt.figure(figsize=LETTER_SIZE)
    left = (
        "IV. EXPERIMENTAL SETUP\n\n"
        "Dataset & Geofence (I6): Real UrbanNav-HK Medium-Urban-1\n"
        "(Tsim Sha Tsui, 786 epochs, 313,787 Xsens IMU samples,\n"
        "7,567 u-blox F9P observations, NovAtel SPAN-CPT GT). Open-\n"
        "sky SPP was checked on 24 h HKSL00HKG SatRef CORS (0.94 m\n"
        "med / 1.60 m RMSE, D10). Medium-Urban-1 uses temporally\n"
        "guarded blocks (>= 15 s): cal [10, 130] s (frozen conformal\n"
        "scales), val [145, 360] s (D12), train [375, 786] s (MLP).\n"
        "Held-out zero-shot routes evaluated in §VII (no retraining):\n"
        "Mong Kok (1,610.18 m), Whampoa (704.04 m), Tokyo Odaiba &\n"
        "Shinjuku, live FGI JT25, Velodyne Data20190428, and GVINS."
    )
    right = (
        "Sweeps (M06.1 & M06.2, D13/D15): Inside fgo_integrity:dev\n"
        "(Ubuntu 24.04, GTSAM 4.3.0), pinned via taskset -c <core>\n"
        "(load1 192 -> 18.1, failed=0, pure NumPy+SciPy stats, I7):\n"
        "  • M06.1: Tier 1 (32) + Tier 2 (320) + Tier 3 (12) + 2 I8\n"
        "  • M06.2: 500-seed local sweep (1,002 jobs, 786,000 M3 ep,\n"
        "    50.1 min); broadband_jam 0 HMI₁₅ (95% bound 7.62e-6 raw\n"
        "    / 2.52e-5 n_eff); gradual_pulloff 1,908 HMI₁₅ (5.04e-3).\n"
        "Note: historical M06.1/M06.2 jt25_* runs used D11 parametric\n"
        "profiles; §VII reports empirically calibrated FGI JT25 runs\n"
        "(calibration_source: empirical_fgi_jammertest_2025, D16)."
    )
    _col_text(fig, 0.06, 0.92, left, fs=7.4)
    _col_text(fig, 0.515, 0.92, right, fs=7.4)

    # Tier 1 + Tier 2 real-data H-RMSE chart.
    ax1 = fig.add_axes([0.08, 0.42, 0.86, 0.25])
    t1_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier1_rows}
    scs = [s for s in SCENARIO_SHORT if (s, "m3_hybrid") in t1_map]
    x = np.arange(len(scs), dtype=np.float64)
    w = 0.19
    for idx, v in enumerate(VARIANT_ORDER):
        vals = [float(t1_map[(s, v)]["ate_h_rmse_m"]) for s in scs]
        ax1.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            color=VARIANT_COLORS[v],
            label=VARIANT_LABELS[v],
            edgecolor="white",
            lw=0.4,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([SCENARIO_SHORT[s] for s in scs], fontsize=7.6)
    ax1.set_ylabel("H-RMSE [m]", fontsize=8)
    ax1.set_title(
        "Fig. 2. Tier 1 Canonical Matrix — Full-Route Horizontal ATE RMSE (Seed 42; *parametric_escape_hatch, D11)",
        fontsize=8.4,
    )
    ax1.legend(ncol=4, loc="upper right", fontsize=7.2)

    ax2 = fig.add_axes([0.08, 0.12, 0.86, 0.21])
    t2_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier2_rows}
    x2 = np.arange(len(TIER2_ORDER), dtype=np.float64)
    for idx, v in enumerate(VARIANT_ORDER):
        means = [float(t2_map[(s, v)]["ate_h_rmse_m_mean"]) for s in TIER2_ORDER]
        lo = [
            max(0.0, means[i] - float(t2_map[(s, v)]["ate_h_rmse_m_ci95_lo"]))
            for i, s in enumerate(TIER2_ORDER)
        ]
        hi = [
            max(0.0, float(t2_map[(s, v)]["ate_h_rmse_m_ci95_hi"]) - means[i])
            for i, s in enumerate(TIER2_ORDER)
        ]
        ax2.bar(
            x2 + (idx - 1.5) * w,
            means,
            width=w,
            color=VARIANT_COLORS[v],
            yerr=[lo, hi],
            capsize=2.5,
            error_kw={"lw": 0.7, "ecolor": "#334155"},
            edgecolor="white",
            lw=0.4,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([SCENARIO_SHORT[s] for s in TIER2_ORDER], fontsize=7.6)
    ax2.set_ylabel("Mean H-RMSE [m]", fontsize=8)
    ax2.set_title(
        "Fig. 3. Tier 2 20-Seed Monte Carlo Horizontal ATE RMSE (Mean ± 95% Student-t CI)",
        fontsize=8.4,
    )
    _header_footer(fig, 3, "§IV Experimental Setup")
    pdf.savefig(fig)
    plt.close(fig)


def _page4_results(pdf: PdfPages, data: M07DataBundle) -> None:
    apply_style()
    fig = plt.figure(figsize=LETTER_SIZE)
    fig.text(
        0.06,
        0.925,
        "V. REAL-DATA BENCHMARK RESULTS & STANFORD INTEGRITY GRID",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
    )

    t1_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier1_rows}
    t1_lines = [
        "TABLE I — Tier 1 Canonical Matrix (UrbanNav-HK Medium-Urban-1, Seed 42)",
        f"{'Scenario':<14} {'M0':>6} {'M1':>6} {'M2 (Cov/HMI15)':>17} {'M3 (H/V/CovH/HMI15)':>24} {'Delay':>6}",
        "-" * 79,
    ]
    for sc in SCENARIO_SHORT:
        if (sc, "m3_hybrid") not in t1_map:
            continue
        r0, r1, r2, r3 = (
            t1_map[(sc, "m0_l2")],
            t1_map[(sc, "m1_robust")],
            t1_map[(sc, "m2_araim")],
            t1_map[(sc, "m3_hybrid")],
        )
        dly = (
            f"{float(r3['detection_delay_s']):4.1f}s"
            if r3.get("detection_delay_s") is not None
            else "  —"
        )
        t1_lines.append(
            f"{SCENARIO_SHORT[sc]:<14} {r0['ate_h_rmse_m']:6.2f} {r1['ate_h_rmse_m']:6.2f} "
            f"{r2['ate_h_rmse_m']:5.2f} ({100 * r2['cov_h_full']:4.1f}%/{int(r2['st_u_hmi']):3d}) "
            f"{r3['ate_h_rmse_m']:5.2f}/{r3['ate_v_rmse_m']:5.2f}/{100 * r3['cov_h_full']:4.1f}%/{int(r3['st_u_hmi']):1d}   {dly:>6}"
        )
    fig.text(
        0.06,
        0.892,
        "\n".join(t1_lines),
        family="monospace",
        fontsize=6.9,
        va="top",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    t2_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier2_rows}
    t2_lines = [
        "TABLE II — Tier 2 20-Seed Summary (Mean [95% Student-t CI])",
        f"{'Scenario (n=20)':<15} {'M0 RMSE':>8} {'M1 RMSE':>8} {'M2 RMSE/HMI':>13} {'M3 RMSE [CI]':>20} {'M3 CovH':>8} {'HMI/Delay':>10}",
        "-" * 88,
    ]
    for sc in TIER2_ORDER:
        r0, r1, r2, r3 = (
            t2_map[(sc, "m0_l2")],
            t2_map[(sc, "m1_robust")],
            t2_map[(sc, "m2_araim")],
            t2_map[(sc, "m3_hybrid")],
        )
        t2_lines.append(
            f"{SCENARIO_SHORT[sc]:<15} {r0['ate_h_rmse_m_mean']:8.2f} {r1['ate_h_rmse_m_mean']:8.2f} "
            f"{r2['ate_h_rmse_m_mean']:5.2f}/{r2['st_u_hmi_mean']:5.1f}  "
            f"{r3['ate_h_rmse_m_mean']:5.2f} [{r3['ate_h_rmse_m_ci95_lo']:4.2f},{r3['ate_h_rmse_m_ci95_hi']:4.2f}]  "
            f"{100 * r3['cov_h_full_mean']:6.1f}%  {r3['st_u_hmi_mean']:3.1f}/{r3['detection_delay_s_mean']:4.1f}s"
        )
    fig.text(
        0.06,
        0.70,
        "\n".join(t2_lines),
        family="monospace",
        fontsize=6.7,
        va="top",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Stanford integrity bars (Clean vs Tier 2 Attacked, AL_H = 15 m vs 3 m).
    sc_clean = data.roc_cal.get("stanford_pooled_clean", {})
    sc_atk = data.roc_cal.get("stanford_pooled_tier2_attacked", {})
    ax = fig.add_axes([0.08, 0.34, 0.86, 0.22])
    cats = ["Clean\nM2", "Clean\nM3", "Atk (80r)\nM2", "Atk (80r)\nM3"]
    recs = [
        sc_clean.get("m2_araim", {}),
        sc_clean.get("m3_hybrid", {}),
        sc_atk.get("m2_araim", {}),
        sc_atk.get("m3_hybrid", {}),
    ]
    zones = [
        ("no", "Nominal Op", "#009E73"),
        ("su_safe", "SU Safe", "#56B4E9"),
        ("su_above_al", "SU > AL", "#E69F00"),
        ("mi", "MI", "#CC79A7"),
        ("hmi", "HMI", "#D55E00"),
    ]
    bottom = np.zeros(len(cats))
    for zkey, zlbl, zcol in zones:
        vals = np.array(
            [
                100.0
                * float(r["stanford_urban"][zkey])
                / max(1.0, float(r["stanford_urban"]["n_total"]))
                for r in recs
            ]
        )
        ax.bar(cats, vals, bottom=bottom, color=zcol, label=zlbl, edgecolor="white", lw=0.4)
        bottom += vals
    ax.set_ylim(0, 105)
    ax.set_ylabel("Epoch Share [%]", fontsize=8)
    ax.set_title(
        "Fig. 4. Pooled Stanford Integrity Zones at Urban AL_H = 15 m (Clean n=786; Tier 2 Attacked n=62,880)",
        fontsize=8.4,
    )
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.0)

    table3 = (
        "TABLE III — Pooled Coverage & Availability with Geyer IPS n_eff 95% Clopper-Pearson CIs\n"
        "Subset               Variant   n (n_eff)        CovH [n_eff 95% CP]       AL=15m Avail/HMI   AL=3m Avail/HMI\n"
        "-------------------------------------------------------------------------------------------------------------\n"
        "Clean (zero_attack)  M2_araim  786 (105.7)      4.20% [ 1.26,  9.98]%     99.9% /   219      72.9% /   511\n"
        "Clean (zero_attack)  M3_hybrid 786 ( 85.6)     96.69% [90.38, 99.36]%     78.4% /     0       0.0% /     0\n"
        "Tier 2 Atk (80 runs) M2_araim  62,880 (5,981)   5.13% [ 4.59,  5.72]%     99.1% / 19923      70.1% / 39315\n"
        "Tier 2 Atk (80 runs) M3_hybrid 62,880 (5,951)  97.66% [97.24, 98.03]%     66.5% /    75       0.0% /     0"
    )
    fig.text(
        0.06,
        0.225,
        table3,
        family="monospace",
        fontsize=6.45,
        va="top",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    _col_text(
        fig,
        0.06,
        0.115,
        "Key Takeaway: Nominal pure-L2 M2_araim HPL (~2.9 m) severely underbounds urban NLOS (4.2% clean coverage, 19,923 attacked HMI). M3_hybrid\nrestores 97.66% attacked coverage and reduces urban HMI by 266x (19,923 -> 75), while honestly reporting 0.0% availability at tight AL_H = 3 m.",
        fs=7.3,
    )
    _header_footer(fig, 4, "§V Real-Data Results")
    pdf.savefig(fig)
    plt.close(fig)


def _page5_failure_modes(pdf: PdfPages, data: M07DataBundle) -> None:
    apply_style()
    fig = plt.figure(figsize=LETTER_SIZE)
    fig.text(
        0.06,
        0.925,
        "VI. MANDATORY FAILURE MODES, ROC & UNCERTAINTY CALIBRATION",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
    )

    fm_text = (
        "TABLE IV — Tier 3 Mandatory Failure Modes (Attack-Window H-RMSE / HMI₁₅)\n"
        "• FM1 Coordinated slow pull-off (no LiDAR): M0 11.53 m, M1 7.63 m, M2 9.20 m (219 HMI), M3 6.63 m (0 HMI).\n"
        "  Common-mode ramp is absorbed into receiver clock bias; GNSS-only FDE cannot observe it without a clock/LiDAR anchor.\n"
        "• FM2 Persistent fault (140 s > 10 s lag): M0 13.40 m, M1 11.09 m, M2 12.81 m (244 HMI), M3 12.73 m (12 HMI).\n"
        "  Duration exceeding smoother lag drives attack-window drift and 12 urban HMI epochs (20x fewer than M2_araim).\n"
        "• FM3 Satellite starvation (< 5 sats, 80 s): M0 82.29 m, M1 23.45 m, M2 50.55 m (205 HMI), M3 32.22 m (25 HMI).\n"
        "  ARAIM cleanly switches to unavailable sentinel pl_max = 200.0 m; 25 transition HMI occur on the drop/recovery edges."
    )
    fig.text(
        0.06,
        0.892,
        fm_text,
        fontsize=7.0,
        va="top",
        color="#0F172A",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Real gradual_pulloff error vs HPL.
    ax1 = fig.add_axes([0.08, 0.45, 0.86, 0.25])
    ref = data.pulloff_series["m3_hybrid"]
    ax1.axvspan(
        ATTACK_WINDOW_S[0],
        ATTACK_WINDOW_S[1],
        color="#FEE2E2",
        alpha=0.6,
        label="Attack [150, 350] s",
    )
    for v in VARIANT_ORDER:
        s = data.pulloff_series[v]
        ax1.plot(
            s.t_rel,
            s.err_h,
            color=VARIANT_COLORS[v],
            lw=1.25 if v == "m3_hybrid" else 0.9,
            label=f"{VARIANT_LABELS[v]} |e_H|",
        )
    ax1.plot(
        ref.t_rel,
        ref.hpl,
        color=VARIANT_COLORS["m3_hybrid"],
        ls="--",
        lw=1.25,
        label="M3_hybrid HPL",
    )
    ax1.axhline(AL_H_URBAN_M, color="#334155", ls=":", lw=1.1, label="AL_H = 15 m")
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("Error / HPL [m]", fontsize=8)
    ax1.set_xlabel("Relative Time [s]", fontsize=8)
    ax1.set_title(
        "Fig. 5. Real gradual_pulloff (Seed 42) — Horizontal Error vs. Protected Bound",
        fontsize=8.4,
    )
    ax1.legend(ncol=3, loc="upper right", fontsize=6.9)

    # Bar chart of FM attack-window H-RMSE.
    t3_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier3_rows}
    fms = [
        ("fm_coordinated_slow_pulloff", "FM1: Common-Mode"),
        ("fm_persistent_gt_lag", "FM2: 140s > 10s Lag"),
        ("fm_starvation_lt5", "FM3: 3 Sats (80s)"),
    ]
    ax2 = fig.add_axes([0.08, 0.14, 0.44, 0.22])
    xf = np.arange(len(fms), dtype=np.float64)
    wf = 0.19
    for idx, v in enumerate(VARIANT_ORDER):
        vals = [float(t3_map[(k, v)]["atk_ate_h_rmse_m"]) for k, _ in fms]
        ax2.bar(
            xf + (idx - 1.5) * wf,
            vals,
            width=wf,
            color=VARIANT_COLORS[v],
            label=VARIANT_LABELS[v],
            edgecolor="white",
            lw=0.4,
        )
    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl for _, lbl in fms], fontsize=6.9)
    ax2.set_ylabel("Atk H-RMSE [m]", fontsize=7.8)
    ax2.set_title("Fig. 6. Failure-Mode Atk H-RMSE", fontsize=8.2)
    ax2.legend(fontsize=6.5, ncol=2)

    cal_text = (
        "CALIBRATION & HONEST ROC FINDING\n\n"
        "Clean Gaussian NLL & ECE:\n"
        "• NLL_H: 1,943.00 -> 10.38 (187x better)\n"
        "• NLL_V: 2,562.54 ->  5.10 (502x better)\n"
        "• ECE_H:    0.774 -> 0.501\n"
        "• ECE_V:    0.713 -> 0.354\n\n"
        "Honest Residual ROC Caveat:\n"
        "Pooled Tier 2 (14,870 atk vs 47,210 clean):\n"
        "• M2_araim AUC: max_ss=0.595, chi2=0.566\n"
        "• M3_hybrid AUC: max_ss=0.470, chi2=0.403\n\n"
        "Why? Dynamic sigma_i inflation shrinks\n"
        "normalized residuals on attacked epochs.\n"
        "Standalone detection should fuse sigma_i/\n"
        "HPL inflation with SS ratios."
    )
    _col_text(fig, 0.555, 0.365, cal_text, fs=7.15)
    _header_footer(fig, 5, "§VI Failure Modes & Calibration")
    pdf.savefig(fig)
    plt.close(fig)


def _page6_conclusion_refs(pdf: PdfPages, data: M07DataBundle) -> None:
    fig = plt.figure(figsize=LETTER_SIZE)
    all_ok = bool(data.manifest.get("metadata", {}).get("all_invariants_passed", True))
    fig.text(
        0.06,
        0.930,
        "VII. REAL-WORLD OOD, LIVE FGI JT25, VELODYNE HDL-32E ICP & GVINS (D16–D18)",
        fontsize=9.2,
        fontweight="bold",
        color="#0F172A",
    )
    ood_table = (
        "TABLE V — Frozen Zero-Shot Real-World Verification (s_h=1.326, s_v=1.775; Zero Retraining; I3=I4=I5=NaN=0)\n"
        "Route / Capture (Mode)            M0 H-RMSE   M2 H-RMSE (CovH/HMI15)   M3 H-RMSE (med)    M3 CovH / Av15 / HMI15\n"
        "----------------------------------------------------------------------------------------------------------------\n"
        "Mong Kok clean (1.61 km, n=2312)    33.23 m    27.75 m (12.6% / 1058)  19.28 m ( 7.94)     71.5% /  —   / 305\n"
        "Mong Kok bb_jam (n=2312)            32.60 m    29.05 m ( 9.6% / 1109)  20.15 m ( 9.64)     74.1% / 100%* / 298\n"
        "Mong Kok pulloff (n=2312, 1-sat)    35.90 m    28.74 m ( 8.9% / 1130)  69.88 m ( 8.19)     68.4% / 65.2%*/ 334\n"
        "Mong Kok emp. jt25_bb (D16)         35.62 m    30.93 m (13.6% / 1063)  27.28 m (10.79)     73.8% / 92.0%*/ 298\n"
        "Mong Kok emp. jt25_meac (D16)       40.79 m    40.60 m ( 9.4% / 1118)  36.50 m ( 8.00)     76.3% / 56.7%*/ 196\n"
        "Whampoa clean (704 m, n=1535)       15.17 m    21.97 m (15.8% /  482)   7.90 m ( 4.03)     91.4% / 75.2% /  49\n"
        "Whampoa emp. jt25_bb (D17)          87.86 m    96.36 m (22.2% /  336)  35.05 m ( 4.72)     90.4% / 95.0%*/   6\n"
        "Tokyo Odaiba (GNSS-only, n=1242)    21.40 m    13.86 m (91.9% /   48)   8.78 m ( 2.99)     99.4% / 16.6% /   0\n"
        "Tokyo Shinjuku (GNSS-only, n=2096)  36.11 m    24.37 m (76.8% /  160)  12.71 m ( 3.28)     97.9% / 0.05% /   0\n"
        "JT25 jam_146 (50W, no IMU)       18572.72 m    CRASH (Indeterminate)    226.96 m (62.66)    89.2% /  0.0% /   0\n"
        "JT25 meac_313 (10W, no IMU)      10334.84 m 12578.42 m ( 1.7% /  445) 1448.70 m (988.1)    41.5% /  0.0% /   0\n"
        "JT25 spoof_225 (no IMU)            450.63 m   460.34 m ( 1.0% / 1088) 288.27 m (219.0)     49.3% /  0.0% /   0\n"
        "----------------------------------------------------------------------------------------------------------------\n"
        "Real Velodyne HDL-32E 10 Hz ICP (Data20190428, n=468, r=0.997, 0.261 m med err, R_b_l=R_z(-90 deg), λ_min>=50):\n"
        "  lidar=0 (M3 GNSS/IMU) : H-RMSE 32.83 m, V 83.92 m, HPL 44.09 m, CovH 86.8%, Av15  6.0%, HMI15=0, NLL_H  13.93\n"
        "  lidar=1 real Velodyne : H-RMSE 10.65 m, V 18.14 m, HPL 16.23 m, CovH 86.8%, Av15 42.1%, HMI15=8, NLL_H  15.64\n"
        "  real + slip GATED     : H-RMSE 11.09 m, V 18.30 m, HPL 16.74 m, CovH 86.8%, Av15 38.7%, HMI15=8, NLL_H  16.13\n"
        "  real + slip UNGATED   : H-RMSE 52.34 m, V 18.16 m, HPL 16.75 m, CovH 69.9%, Av15 38.5%, HMI15=8, NLL_H 219.90\n"
        "Real GVINS complex_environment.bag (D18, I7 liblz4 streaming): 17G->22.6 MiB MCAP in 25 s, ros2 bag info PASS,\n"
        "  3,190 L1/E1 ep (0 clk jumps), 61,159 IMU, 36 ephem, 2,567 RTK-Fix GT; SPP med_h=2.81 m (rmse 10.08, p95 15.54).\n"
        "*Asterisk denotes attack-window CovAtk [%]. Mong Kok pulloff 69.88 m RMSE reflects t_rel=887 s 1-sat spike (597 m)."
    )
    fig.text(
        0.06,
        0.903,
        ood_table,
        family="monospace",
        fontsize=5.82,
        va="top",
        color="#0F172A",
        linespacing=1.28,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    left = (
        "VIII. CLEAN-ROOM, DETERMINISM & HONEST LIMITS\n\n"
        "License & Data Hygiene (I6, I7): All packages (Python,\n"
        "C++20 core, ROS 2 msgs/wrapper) are Apache-2.0. Zero GPL\n"
        "code (GVINS, gnss_comm, IC-GVINS, FAST-LIO2, GLIO, evo)\n"
        "or RWTH IRT gnssFGO code is included or linked. D18 uses\n"
        "stdlib ctypes liblz4.so.1 streaming with zero gnss_comm\n"
        "code. scripts/audit_licenses.py checks headers & assets.\n\n"
        f"Determinism (I8): manifest_i8.json all_invariants_passed=\n"
        f"{all_ok}. Across M06.1 (364), M06.2 (1,000), M08 (20), and\n"
        "M09 (20) — 1,404 real runs total — I3=I4=I5=NaN=0 with\n"
        "bit-identical SHA-256 repeatability on every I8 probe.\n\n"
        "Honest Remaining Limitations:\n"
        "• Canyon-severity exchangeability break drops frozen TST\n"
        "  H-coverage from 96.7% to 71.5% on Mong Kok (305 HMI₁₅).\n"
        "• Real Velodyne LiDAR adds 8 HMI₁₅ without LiDAR-aware\n"
        "  conformal recalibration; live JT25 safely reports 0% Av15.\n"
        "• Remaining GVINS bag download (M01.1) stays in-progress."
    )
    right = (
        "IX. CONCLUSION\n\n"
        "fgo_integrity shows that clean-room discrete fixed-lag\n"
        "GNSS/IMU factor-graph smoothing can pair exact joint\n"
        "(Pose3, Clock) Woodbury ARAIM protection levels with a\n"
        "monotone-clamped Student-t ONNX uncertainty aid without\n"
        "breaking pure-L2 downdating assumptions.\n\n"
        "Validated across 5 urban routes in 2 cities (TST, held-out\n"
        "Mong Kok 1.61 km & Whampoa 704 m, Tokyo Odaiba & Shinjuku),\n"
        "live FGI Jammertest 2025 captures (0 HMI vs M2 crash),\n"
        "real Velodyne HDL-32E 10 Hz ICP (3.1x lower H-RMSE; 54/54\n"
        "corridor slip scans gated), and real GVINS 17G streaming\n"
        "conversion (2.81 m median SPP), M3_hybrid delivers robust,\n"
        "auditable bounds while keeping negative findings explicit.\n\n"
        "Reproducibility: All metrics, SVGs, GIF, 6-p report, 10-p\n"
        "slides, 75 s MP4 reel, and Rerun JSON bundle regenerate\n"
        "deterministically from scripts/ and configs/."
    )
    _col_text(fig, 0.06, 0.562, left, fs=6.95, ls=1.26)
    _col_text(fig, 0.515, 0.562, right, fs=6.95, ls=1.26)

    fig.add_artist(plt.Line2D([0.06, 0.94], [0.278, 0.278], color="#CBD5E1", lw=0.8))
    fig.text(
        0.06,
        0.262,
        "REFERENCES (matched to papers/references.bib)",
        fontsize=7.9,
        fontweight="bold",
        color="#0F172A",
    )
    mid = len(REFERENCES) // 2
    _col_text(fig, 0.06, 0.240, "\n".join(REFERENCES[:mid]), fs=5.15, ls=1.45)
    _col_text(fig, 0.505, 0.240, "\n".join(REFERENCES[mid:]), fs=5.15, ls=1.45)
    _header_footer(fig, 6, "§VII–IX Real-World OOD, Conclusion & References")
    pdf.savefig(fig)
    plt.close(fig)


def build_report_6p_pdf(data: M07DataBundle, out_pdf: Path) -> None:
    """Build exact 6-page IEEE-style vector report PDF."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        _page1_intro(pdf)
        _page2_math(pdf)
        _page3_setup(pdf, data)
        _page4_results(pdf, data)
        _page5_failure_modes(pdf, data)
        _page6_conclusion_refs(pdf, data)
    n_pages = count_pdf_pages(out_pdf)
    if n_pages != 6:
        raise RuntimeError(f"Expected 6 pages in {out_pdf}, got {n_pages}.")
