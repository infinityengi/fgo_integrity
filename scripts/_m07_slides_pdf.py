#!/usr/bin/env python3
"""Generate exact 10-page 16:9 PDF slide deck mirroring slides/fgo_integrity_slides.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from _m07_common import (
    SCENARIO_SHORT,
    TIER2_ORDER,
    VARIANT_COLORS,
    VARIANT_LABELS,
    VARIANT_ORDER,
    M07DataBundle,
    apply_style,
    count_pdf_pages,
)

SLIDE_SIZE = (13.333, 7.5)


def _slide_frame(fig: plt.Figure, idx: int, title: str, subtitle: str = "") -> None:
    fig.patch.set_facecolor("#FFFFFF")
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.90), 1.0, 0.10, transform=fig.transFigure, facecolor="#0F172A", edgecolor="none"
        )
    )
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.892),
            1.0,
            0.008,
            transform=fig.transFigure,
            facecolor="#009E73",
            edgecolor="none",
        )
    )
    fig.text(0.04, 0.95, title, fontsize=19, fontweight="bold", color="#FFFFFF", va="center")
    if subtitle:
        fig.text(0.04, 0.845, subtitle, fontsize=11.5, color="#475569", va="center")
    fig.text(
        0.04,
        0.03,
        "fgo_integrity  •  Apache-2.0  •  5 Urban Routes (HK & Tokyo)  •  Live FGI JT25  •  Velodyne ICP  •  GVINS (D16–D18)",
        fontsize=9.0,
        color="#64748B",
    )
    fig.text(
        0.96, 0.03, f"{idx} / 10", fontsize=9.5, color="#334155", fontweight="bold", ha="right"
    )


def _bullets(
    fig: plt.Figure,
    x: float,
    y: float,
    items: list[str],
    *,
    fs: float = 13.0,
    step: float = 0.095,
    color: str = "#1E293B",
) -> None:
    for i, item in enumerate(items):
        fig.text(
            x, y - i * step, f"•  {item}", fontsize=fs, color=color, va="top", linespacing=1.35
        )


def build_slides_10p_pdf(data: M07DataBundle, out_pdf: Path) -> None:
    """Build exact 10-page 16:9 presentation PDF."""
    apply_style()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        # Slide 1: Title
        fig = plt.figure(figsize=SLIDE_SIZE)
        fig.patch.set_facecolor("#0F172A")
        fig.add_artist(
            mpatches.Rectangle(
                (0.0, 0.0),
                0.018,
                1.0,
                transform=fig.transFigure,
                facecolor="#009E73",
                edgecolor="none",
            )
        )
        fig.text(0.07, 0.66, "fgo_integrity", fontsize=44, fontweight="bold", color="#FFFFFF")
        fig.text(
            0.07,
            0.54,
            "Integrity-Aware Discrete Fixed-Lag GNSS/IMU\nFactor-Graph Localization & Woodbury ARAIM",
            fontsize=21,
            color="#E2E8F0",
            linespacing=1.3,
        )
        fig.text(
            0.07,
            0.34,
            "Om Prakash Sahu  •  RWTH Aachen University\nClean-Room Apache-2.0  •  ROS 2 Jazzy + GTSAM 4.3.0  •  v1.0.0 + D16–D18 Showcase",
            fontsize=13.5,
            color="#94A3B8",
            linespacing=1.45,
        )
        fig.text(
            0.07,
            0.14,
            "Civil defensive research only • Real HK (TST, Mong Kok, Whampoa), Tokyo (Odaiba, Shinjuku), FGI JT25, Velodyne HDL-32E & GVINS",
            fontsize=10.2,
            color="#56B4E9",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 2: Motivation
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            2,
            "Problem & Motivation",
            "Why urban GNSS/IMU needs calibrated integrity bounds, not just lower RMSE",
        )
        _bullets(
            fig,
            0.06,
            0.74,
            [
                "Urban canyons induce severe NLOS multipath; RF attacks add jamming, meaconing, and slow pull-offs.",
                "Robust M-estimation (IRLS/GNC) improves trajectory RMSE but emits no calibrated Protection Level.",
                "Naive nominal Gaussian ARAIM severely underbounds urban errors (4.2% clean coverage on F9P).",
                "Mixing IRLS weights into unweighted Woodbury downdates breaks PSD exactness (Errata Fix #2).",
                "Goal: clean-room Apache-2.0 stack with hard invariants I1–I8 and honest negative reporting.",
            ],
            fs=13.8,
            step=0.115,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 3: Architecture & Separated Ablation Ladder
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            3,
            "Architecture & Separated Ablation Ladder",
            "Strict isolation keeps Woodbury downdates algebraically exact (Decision D2)",
        )
        cards = [
            (
                0.05,
                0.42,
                0.21,
                0.34,
                "#FFF7ED",
                "#D55E00",
                "M0_l2",
                "Pure L2 Gaussian\n(el / C/N0 sigma)\nNo FDE / no PL\n23.37 m clean",
            ),
            (
                0.28,
                0.42,
                0.21,
                0.34,
                "#FEFCE8",
                "#E69F00",
                "M1_robust",
                "Barron / Cauchy IRLS\n+ epoch-local GNC\nNo Woodbury PL\n7.11 m clean",
            ),
            (
                0.51,
                0.42,
                0.21,
                0.34,
                "#EFF6FF",
                "#0072B2",
                "M2_araim",
                "Pure L2 + hard FDE\nJoint (Pose3, Clock)\nWoodbury ARAIM\n16.59 m / 4.2% cov",
            ),
            (
                0.74,
                0.42,
                0.21,
                0.34,
                "#ECFDF5",
                "#009E73",
                "M3_hybrid",
                "Pure L2 + ONNX clamp\nStudent-t + s >= 1.0\nI3 / I4 / I5 enforced\n5.92 m / 96.7% cov",
            ),
        ]
        for x, y, w, h, fc, ec, head, body in cards:
            fig.add_artist(
                mpatches.FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    transform=fig.transFigure,
                    boxstyle="round,pad=0.012",
                    facecolor=fc,
                    edgecolor=ec,
                    lw=2.2,
                )
            )
            fig.text(
                x + w / 2,
                y + h - 0.05,
                head,
                ha="center",
                va="top",
                fontsize=16,
                fontweight="bold",
                color=ec,
            )
            fig.text(
                x + w / 2,
                y + 0.14,
                body,
                ha="center",
                va="center",
                fontsize=12,
                color="#1E293B",
                linespacing=1.45,
            )
        fig.text(
            0.50,
            0.22,
            "Hard Invariants:  I1 Jacobians <1e-6  •  I2 Woodbury <1e-9  •  I3 Monotone Clamp  •  I4 Radial HPL  •  I5 s≥1.0  •  I6 Geofence ≥500m  •  I7 Apache-2.0  •  I8 Bit-Exact",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 4: Woodbury & Radial ARAIM Math
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            4,
            "Joint (Pose3, Clock) Woodbury ARAIM",
            "Exact fixed-lag downdating with GTSAM Pose3 right-retraction Jacobians (SPEC.md)",
        )
        _bullets(
            fig,
            0.06,
            0.74,
            [
                "IMU Topology (D3): gtsam::ImuFactor + BetweenFactor<ConstantBias> (no CombinedImuFactor double RW).",
                "Joint Marginal: extract P^(0) over {X(k), C(k)} via iSAM2 jointMarginalCovariance.",
                "Woodbury Downdate (I2 < 1e-9): S_k = R_k - H_k P^(0) H_k^T (PSD),  P^(k) = P^(0) + P^(0) H_k^T S_k^-1 H_k P^(0).",
                "Radial HPL (I4): 1D bisection solves PL_E, PL_N, PL_U; combine via HPL = hypot(PL_E, PL_N) >= max.",
                "Starvation Sentinel (D13): exact pl_max_m = 200.0 m when < 4 sats or covariance unavailable.",
            ],
            fs=13.2,
            step=0.115,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 5: Student-t ONNX & Conformal Clamps
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            5,
            "Grey-Box Student-t ONNX & Split Conformal",
            "Why heavy-tailed credibility beat quadratic Gaussian NLL on urban data (D12)",
        )
        _bullets(
            fig,
            0.06,
            0.74,
            [
                "Model: uncert_ublox_mit.onnx (10→32→16→2 float32 MLP, opset 13, MIT/Apache-2.0 clean, parity 3.21e-7).",
                "Quadratic Gaussian NLL failed: over-inflated clean LOS (11.5–13.2 m), 117.97 m H-RMSE drift.",
                "Student-t NLL (ν=2.0) + damped diff-GN: crisp 2.18 m clean LOS vs 26.45 m NLOS (12.15× contrast).",
                "Monotone Clamps (I3): σ̂_i ≥ σ_floor(el_i) and P̂_fault,i ≥ P_sat,min (0/2,358 adversarial violations).",
                "Frozen Split-Conformal (I5): calibrated on [10, 130] s → s_h = 1.325901, s_v = 1.774577 ≥ 1.0.",
            ],
            fs=13.2,
            step=0.115,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 6: Real-Data Benchmark Setup
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            6,
            "Real-Data Benchmark & OOD Scope (M06–M09)",
            "1,404 deterministic real runs across 5 urban routes, live FGI JT25, Velodyne ICP & GVINS",
        )
        _bullets(
            fig,
            0.06,
            0.74,
            [
                "TST Medium-Urban-1: cal [10,130]s / val [145,360]s / train [375,786]s; frozen model & scales reused zero-shot.",
                "M06.1 (366 jobs) + M06.2 500-seed local sweep (1,002 jobs, 786,000 M3 epochs, 50.1 min, taskset -c pinned).",
                "Held-out HK (I6): Mong Kok (1,610.18 m, n=2,312) & Whampoa (704.04 m, n=1,535) — zero retraining.",
                "Cross-city Tokyo (--use-imu 0): Odaiba (n=1,242) & Shinjuku (n=2,096); live FGI JT25 (Fairdata 095782a8).",
                "D17/D18 sensors: real Velodyne HDL-32E 10 Hz ICP (467 scans) & GVINS complex_environment.bag (17G→22.6 MiB).",
            ],
            fs=12.6,
            step=0.115,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 7: Tier 1 / Tier 2 Results (with embedded chart)
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            7,
            "Tier 1 & Tier 2 Real-Data Results",
            "M3_hybrid leads every scenario on accuracy, coverage, and HMI across 20 seeds",
        )
        ax = fig.add_axes([0.07, 0.16, 0.56, 0.58])
        t2_map = {(str(r["scenario"]), str(r["variant"])): r for r in data.tier2_rows}
        x = np.arange(len(TIER2_ORDER), dtype=np.float64)
        w = 0.19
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
            ax.bar(
                x + (idx - 1.5) * w,
                means,
                width=w,
                color=VARIANT_COLORS[v],
                label=VARIANT_LABELS[v],
                yerr=[lo, hi],
                capsize=3,
                error_kw={"lw": 0.9, "ecolor": "#334155"},
            )
        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_SHORT[s] for s in TIER2_ORDER], fontsize=10.5)
        ax.set_ylabel("Mean Horizontal ATE RMSE [m]", fontsize=11)
        ax.set_title("Tier 2 20-Seed H-RMSE (Mean ± 95% t-CI)", fontsize=12)
        ax.legend(ncol=2, fontsize=9.5)
        _bullets(
            fig,
            0.66,
            0.70,
            [
                "Clean zero_attack:\n  M3 5.92 m vs M1 7.11 m\n  M2 16.59 m vs M0 23.37 m",
                "Tier 2 Attacked (20 seeds):\n  M3 6.32–6.87 m H-RMSE\n  0 HMI₁₅ on bb/swp/jt25_bb*",
                "M06.2 500-seed bb_jam:\n  0 HMI₁₅ (393k ep, 50.1 m)\n  95% bound: 7.62e-6 raw",
                "Gradual pull-off (500 seeds):\n  94.3% cov, 1,908 HMI₁₅\n  (5.04e-3 raw bound)",
            ],
            fs=11.3,
            step=0.145,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 8: Stanford Grid & Calibration
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            8,
            "Stanford Integrity Grid & Calibration",
            "266× fewer urban HMI events and 187× lower clean horizontal Gaussian NLL",
        )
        sc_clean = data.roc_cal.get("stanford_pooled_clean", {})
        sc_atk = data.roc_cal.get("stanford_pooled_tier2_attacked", {})
        ax = fig.add_axes([0.07, 0.19, 0.50, 0.55])
        cats = ["Clean\nM2", "Clean\nM3", "Atk (80r)\nM2", "Atk (80r)\nM3"]
        recs = [
            sc_clean.get("m2_araim", {}),
            sc_clean.get("m3_hybrid", {}),
            sc_atk.get("m2_araim", {}),
            sc_atk.get("m3_hybrid", {}),
        ]
        zones = [
            ("no", "Nominal", "#009E73"),
            ("su_safe", "SU Safe", "#56B4E9"),
            ("su_above_al", "SU>AL", "#E69F00"),
            ("mi", "MI", "#CC79A7"),
            ("hmi", "HMI", "#D55E00"),
        ]
        bottom = np.zeros(len(cats))
        for zk, zl, zc in zones:
            vals = np.array(
                [
                    100.0
                    * float(r["stanford_urban"][zk])
                    / max(1.0, float(r["stanford_urban"]["n_total"]))
                    for r in recs
                ]
            )
            ax.bar(cats, vals, bottom=bottom, color=zc, label=zl, edgecolor="white", lw=0.6)
            bottom += vals
        ax.set_ylim(0, 105)
        ax.set_ylabel("Epoch Share [%]", fontsize=11)
        ax.set_title("Stanford Zones @ AL_H = 15 m", fontsize=12)
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
        _bullets(
            fig,
            0.61,
            0.71,
            [
                "Clean CovH: M3 96.69% (n_eff=85.6)\n  vs M2 4.20% (219 HMI → 0 HMI)",
                "Attacked CovH (n=62,880, n_eff=5,951):\n  M3 97.66% [97.24, 98.03]% (75 HMI)\n  vs M2 5.13% (19,923 HMI)",
                "Clean NLL_H: 1,943.00 → 10.38 (187×)",
                "Clean NLL_V: 2,562.54 → 5.10 (502×)",
                "Honest AL_H = 3 m: M3 0.0% avail\n  (M2 70.1% avail with 39,315 HMI!)",
            ],
            fs=11.4,
            step=0.125,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 9: Real-World OOD, Live JT25, Velodyne ICP & Failure Modes
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            9,
            "Real-World OOD, Live JT25, Velodyne ICP & Limits",
            "D16–D18 closed D11/D12 zero-shot — keeping every honest negative finding visible",
        )
        fig.add_artist(
            mpatches.FancyBboxPatch(
                (0.045, 0.14),
                0.45,
                0.62,
                transform=fig.transFigure,
                boxstyle="round,pad=0.012",
                facecolor="#F8FAFC",
                edgecolor="#0072B2",
                lw=1.6,
            )
        )
        fig.text(
            0.06,
            0.735,
            "D16–D18 Real-World Zero-Shot Highlights",
            fontsize=12.8,
            fontweight="bold",
            color="#0072B2",
        )
        _bullets(
            fig,
            0.06,
            0.675,
            [
                "Mong Kok (1.61 km): 19.28 m (7.94 med, NLL\n  3,460→42); jt25_bb HMI₁₅ 1,063→298 (3.6×).",
                "Whampoa (704 m, n=1,535): clean 7.90 m\n  (91.4% cov); emp. jt25_bb 6 vs 336 HMI (56×).",
                "Live FGI JT25 (no IMU): M3 0 HMI / 0% Av15;\n  M2 crashed on jam_146 (1,533 HMI rest).",
                "Tokyo zero-shot: Odaiba 8.78 m / 99.4% /\n  0 HMI; Shinjuku 12.71 m / 97.9% / 0 HMI.",
                "Velodyne HDL-32E ICP: H-RMSE 32.8→10.7 m,\n  Av15 6%→42%, 54/54 slip gated (11 vs 52 m).",
                "GVINS bag (17G→22.6 MiB MCAP, I7): 3,190\n  L1/E1 ep, SPP med_h = 2.81 m (corridor).",
            ],
            fs=9.7,
            step=0.090,
        )
        fig.add_artist(
            mpatches.FancyBboxPatch(
                (0.515, 0.14),
                0.44,
                0.62,
                transform=fig.transFigure,
                boxstyle="round,pad=0.012",
                facecolor="#FFF7ED",
                edgecolor="#D55E00",
                lw=1.6,
            )
        )
        fig.text(
            0.53,
            0.735,
            "Failure Modes & Honest Caveats",
            fontsize=12.8,
            fontweight="bold",
            color="#D55E00",
        )
        _bullets(
            fig,
            0.53,
            0.675,
            [
                "FM1 common-mode ramp (no LiDAR): absorbed\n  in clock bias; Velodyne ICP cuts RMSE 3.1×.",
                "FM2 persistent fault (140 s > lag): 12.73 m\n  atk RMSE, 12 HMI₁₅ (vs 244 in M2_araim).",
                "FM3 starvation (< 5 sats): pl_max=200 m\n  sentinel; 25 transition edge HMI₁₅.",
                "OOD exchangeability break: frozen TST scale\n  drops Mong Kok cov 96.7% → 71.5% (305 HMI).",
                "Mong Kok pulloff 69.9 m RMSE (8.2 m med):\n  t_rel=887 s 1-sat spike (597.2 m).",
                "Residual ROC AUC drops under σ inflation\n  (0.470 vs 0.595); LiDAR adds 8 uncal. HMI₁₅.",
            ],
            fs=9.7,
            step=0.090,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 10: Clean-Room Engineering & Next Steps
        fig = plt.figure(figsize=SLIDE_SIZE)
        _slide_frame(
            fig,
            10,
            "Clean-Room Engineering & Summary",
            "Apache-2.0 portfolio verified across 5 urban routes, live RF, real LiDAR & GVINS",
        )
        _bullets(
            fig,
            0.06,
            0.73,
            [
                "1,404 real runs (M06.1 364 + M06.2 1,000 + M08 20 + M09 20): I3=I4=I5=NaN=0, I8 SHA-256 bit-exact.",
                "Strict Apache-2.0 audit (scripts/audit_licenses.py, I7): zero GPL, gnss_comm, GVINS, evo, or gnssFGO.",
                "Closed D16/D17: Mong Kok (1.61 km), Whampoa (704 m), live FGI JT25, Tokyo Odaiba/Shinjuku, Velodyne ICP.",
                "Closed D18: real GVINS complex_environment.bag (17G→22.6 MiB MCAP, ros2 bag info PASS, SPP med 2.81 m).",
                "Open follow-ups: LiDAR-aware conformal recalibration, fused σ/HPL detector, remaining GVINS bag (M01.1).",
            ],
            fs=12.6,
            step=0.115,
        )
        fig.text(
            0.50,
            0.14,
            "github.com/infinityengi/fgo_integrity   •   infinityengi.github.io/fgo_integrity",
            ha="center",
            fontsize=13.5,
            fontweight="bold",
            color="#0072B2",
        )
        pdf.savefig(fig)
        plt.close(fig)

    n_pages = count_pdf_pages(out_pdf)
    if n_pages != 10:
        raise RuntimeError(f"Expected 10 pages in {out_pdf}, got {n_pages}.")
