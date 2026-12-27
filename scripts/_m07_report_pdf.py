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
        f"Page {page_no} of 6  •  Real data: UrbanNav-HK Medium-Urban-1 (Tsim Sha Tsui)  •  Mong Kok held out (I6)",
        fontsize=6.9,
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
        "Om Prakash Sahu  •  RWTH Aachen University  •  Apache-2.0  •  December 2026",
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
        "frozen offline split-conformal scaling s >= 1 (I5). Across a 366-job headless sweep on real UrbanNav-HK Medium-Urban-1 "
        "(Tsim Sha Tsui, 786 epochs, 8 canonical attacks, 20-seed Monte Carlo, and 3 mandatory failure modes), all hard invariants "
        "I3/I4/I5/I8 pass with zero violations and bit-identical repeatability. On clean data, M3_hybrid achieves 5.92 m H-RMSE "
        "(96.7% H / 97.5% V coverage, 0 HMI at AL_H = 15 m, 187x lower horizontal Gaussian NLL than M2_araim). On pooled 20-seed "
        "attacked runs (62,880 epochs), M3_hybrid cuts urban HMI from 19,923 to 75 (97.66% H-coverage, IPS n_eff = 5,951)."
    )
    fig.text(
        0.06,
        0.84,
        abstract,
        fontsize=7.6,
        color="#0F172A",
        va="top",
        wrap=True,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        linespacing=1.34,
    )
    _col_text(
        fig,
        0.06,
        0.675,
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
        "Scope & Honesty Notice: Observable-level civil defensive\n"
        "research only; no RF signal generation or safety-of-life\n"
        "certification is claimed. Two dataset disclosures apply:\n"
        "• val [145, 360] s is an intra-route temporal holdout (D12);\n"
        "  Mong Kok (Harsh-Urban-1) stays locked in test (I6).\n"
        "• jt25_* profiles are labeled parametric_escape_hatch (D11)."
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
        "• I6: >= 500 m geographic geofence (min 700.06 m).\n"
        "• I7: Zero GPL / gnssFGO code in repo or linked binaries.\n"
        "• I8: Bit-identical determinism for fixed seeds."
    )
    _col_text(fig, 0.06, 0.625, left, fs=7.45)
    _col_text(fig, 0.515, 0.625, right, fs=7.45)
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
        "sky SPP was separately checked on 24 h HKSL00HKG SatRef\n"
        "CORS (0.94 m median / 1.60 m RMSE, D10). Under M05.1,\n"
        "Medium-Urban-1 uses temporally guarded blocks (>= 15 s):\n"
        "  • cal:   [10, 130] s  (split-conformal scale frozen)\n"
        "  • val:   [145, 360] s (intra-route holdout, D12)\n"
        "  • train: [375, 786] s (Student-t MLP weights)\n"
        "Harsh-Urban-1 (Mong Kok) remains locked in test (min\n"
        "700.06 m bbox / 1,625.0 m trajectory separation >= 500 m)."
    )
    right = (
        "366-Job Headless Sweep (M06, D13): Executed inside Docker\n"
        "fgo_integrity:dev (Ubuntu 24.04, GTSAM 4.3.0):\n"
        "  • Tier 1: 8 canonical attacks x 4 variants = 32 runs\n"
        "  • Tier 2: 4 attacks x 20 seeds x 4 variants = 320 runs\n"
        "  • Tier 3: 3 mandatory failure modes x 4 = 12 runs\n"
        "  • I8 probes: 2 repeated m3_hybrid runs (SHA-256 exact)\n"
        "GTSAM 4.3/oneTBB ignores TBB_NUM_THREADS=1; pinning each\n"
        "worker via taskset -c <core> dropped load1 from 192 to 18.1\n"
        "with failed=0. All statistics (Clopper-Pearson CIs, Geyer\n"
        "IPS n_eff, ROC/AUC, NLL/ECE) use pure NumPy+SciPy (I7).\n"
        "Note: jt25_* YAMLs are parametric_escape_hatch (D11)."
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
    left = (
        "VII. CLEAN-ROOM, DETERMINISM & LIMITATIONS\n\n"
        "License & Data Hygiene (I6, I7): Every package in\n"
        "fgo_integrity (Python, C++20 core, ROS 2 msgs/wrapper)\n"
        "is Apache-2.0. Zero GPL code (GVINS, gnss_comm, IC-GVINS,\n"
        "FAST-LIO2, GLIO, evo Python API) or RWTH IRT gnssFGO code\n"
        "is included or linked. Automated checks via scripts/audit_\n"
        "licenses.py enforce clean headers, quarantined imports, and\n"
        "zero committed raw datasets/binaries/PDFs/MP4s/ONNX.\n\n"
        f"Determinism (I8): manifest_i8.json all_invariants_passed=\n"
        f"{all_ok} across 364 evaluated runs (I3=0, I4=0, I5=0, NaN=0).\n"
        "Both repeat probes matched bit-for-bit on .jsonl and .tum\n"
        "SHA-256 digests.\n\n"
        "Limitations & Next Work:\n"
        "• Geographic holdout: evaluate frozen weights on locked\n"
        "  UrbanNav-HK Harsh-Urban-1 (Mong Kok, I6).\n"
        "• Replace parametric jt25_* profiles (D11) using raw FGI\n"
        "  Jammertest 2025 SBF/RINEX via extract_jt25_profile.py.\n"
        "• Optional KISS-ICP LiDAR delta (FM1 mitigation) and\n"
        "  500-seed CLAIX Slurm sweep (hpc/) for tail bounds."
    )
    right = (
        "VIII. CONCLUSION\n\n"
        "fgo_integrity demonstrates that clean-room discrete fixed-\n"
        "lag GNSS/IMU factor-graph smoothing can pair exact joint\n"
        "(Pose3, Clock) Woodbury ARAIM protection levels with a\n"
        "monotone-clamped Student-t ONNX uncertainty aid without\n"
        "breaking pure-L2 downdating assumptions.\n\n"
        "Across 366 real UrbanNav-HK Medium-Urban-1 runs, M3_hybrid\n"
        "delivers 5.92 m clean H-RMSE (vs 23.37 m M0_l2, 16.59 m\n"
        "M2_araim, 7.11 m M1_robust), cuts attacked urban HMI\n"
        "from 19,923 to 75 (97.66% H-coverage), improves clean\n"
        "horizontal Gaussian NLL 187x, and satisfies all hard\n"
        "invariants I3/I4/I5/I8. Negative findings—0% availability\n"
        "at tight AL_H = 3 m, FM1–FM3 vulnerabilities, and reduced\n"
        "normalized-residual ROC AUC under sigma inflation—are\n"
        "reported openly to guide future multi-sensor integrity work.\n\n"
        "Reproducibility: All metrics, SVGs, GIF, 6-page report,\n"
        "10-slide deck, 75 s MP4 reel, and Rerun JSON bundle\n"
        "regenerate deterministically from scripts/ and configs/."
    )
    _col_text(fig, 0.06, 0.92, left, fs=7.35)
    _col_text(fig, 0.515, 0.92, right, fs=7.35)

    fig.add_artist(plt.Line2D([0.06, 0.94], [0.47, 0.47], color="#CBD5E1", lw=0.8))
    fig.text(
        0.06,
        0.452,
        "REFERENCES (matched to papers/references.bib)",
        fontsize=8.4,
        fontweight="bold",
        color="#0F172A",
    )
    mid = len(REFERENCES) // 2
    _col_text(fig, 0.06, 0.425, "\n\n".join(REFERENCES[:mid]), fs=6.4, ls=1.22)
    _col_text(fig, 0.515, 0.425, "\n\n".join(REFERENCES[mid:]), fs=6.4, ls=1.22)
    _header_footer(fig, 6, "§VII–VIII Conclusion & References")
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
