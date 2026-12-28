"""Generate portfolio-grade vector SVGs and animated GIF for fgo_integrity.

All simulation plots are explicitly labeled as analytical synthetic smoke
verification (M00). Real UrbanNav & Jammertest evaluations are tracked in M01-M07.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

from fgo_integrity.synthetic_sim import run_synthetic_spoof_benchmark

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
STYLE = ROOT / "fgo_integrity_style.mplstyle"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    ls: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
        linestyle=ls,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.63,
        title,
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.3,
        color="#334155",
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
    color: str = "#334155",
    lx: float = 0.0,
    ly: float = 0.025,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4, "mutation_scale": 12},
    )
    if label:
        ax.text(
            0.5 * (x0 + x1) + lx,
            0.5 * (y0 + y1) + ly,
            label,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
        )


def make_architecture_svg() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.955,
        "fgo_integrity System Architecture  ·  Clean-Room Discrete Fixed-Lag + Woodbury ARAIM",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.90,
        "ROS 2 Jazzy  |  GTSAM 4.3+ (Apache-2.0 core)  |  Monotone-Clamped ONNX Aid (I3, I5)  |  Headless HPC Runner",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#475569",
    )

    # Column 1: Inputs & Injector
    _box(
        ax,
        0.02,
        0.61,
        0.17,
        0.21,
        "Raw GNSS",
        "RINEX / .mcap\nρ, Doppler, C/N0",
        "#EFF6FF",
        "#0072B2",
    )
    _box(
        ax,
        0.02,
        0.34,
        0.17,
        0.21,
        "IMU Stream",
        "100-400 Hz accel/gyro\nImuFactor + Bias RW",
        "#F0FDF4",
        "#009E73",
    )
    _box(
        ax,
        0.02,
        0.07,
        0.17,
        0.21,
        "LiDAR (Optional)",
        "KISS-ICP SE(3) delta\nMIT · degeneracy gate",
        "#F8FAFC",
        "#64748B",
        ls="--",
    )

    # Column 2: Injector + ONNX Front-end
    _box(
        ax,
        0.24,
        0.61,
        0.17,
        0.21,
        "Interference Sim",
        "Jammertest-25 calibrated\njam / pull-off / meacon",
        "#FFF7ED",
        "#D55E00",
    )
    _box(
        ax,
        0.45,
        0.61,
        0.18,
        0.21,
        "ONNX + Safety Clamp",
        "σ̂ᵢ ≥ σ_min(elᵢ)  [I3]\nP̂ᵢ ∈ [1e-5, 1e-2]",
        "#FDF4FF",
        "#CC79A7",
    )

    # Column 3: Fixed-Lag Smoother
    _box(
        ax,
        0.45,
        0.22,
        0.19,
        0.31,
        "Fixed-Lag FGO",
        "GTSAM 4.3 C++20\nPose3 · V · B · Clock\nPure L2 for M2/M3\n(M1 Barron separated)",
        "#ECFEFF",
        "#0284C7",
    )

    # Column 4: Integrity Monitor
    _box(
        ax,
        0.69,
        0.28,
        0.145,
        0.48,
        "Woodbury ARAIM",
        "Joint (X_k, C_k)\nS_k = R - H P0 Hᵀ\nχ² + SS-FDE\nHPL = hypot(E, N)\nConformal s ≥ 1 [I5]\nBias Freeze @ ALERT",
        "#FEF2F2",
        "#DC2626",
    )

    # Column 5: Outputs
    _box(
        ax,
        0.87,
        0.58,
        0.115,
        0.21,
        "ROS 2 Topics",
        "odom · PL\nstatus · diag",
        "#F1F5F9",
        "#334155",
    )
    _box(ax, 0.87, 0.30, 0.115, 0.21, "Rerun 3D", ".rrd replay\nHPL ellipse", "#F1F5F9", "#334155")
    _box(
        ax,
        0.87,
        0.08,
        0.115,
        0.16,
        "Parquet / CI",
        "Stanford · ROC\nClopper-Pearson",
        "#F1F5F9",
        "#334155",
    )

    # Arrows
    _arrow(ax, 0.19, 0.715, 0.24, 0.715, "/gnss/obs", ly=0.048)
    _arrow(ax, 0.41, 0.715, 0.45, 0.715, "attacked", ly=0.055)
    _arrow(ax, 0.54, 0.61, 0.54, 0.53, "clamped σ̂, P̂", lx=0.065, ly=0.0)
    _arrow(ax, 0.19, 0.445, 0.45, 0.415, "/imu/data")
    _arrow(ax, 0.19, 0.175, 0.45, 0.30, "/lidar/odom", ly=-0.03)
    _arrow(ax, 0.64, 0.40, 0.69, 0.46, "P0, H, e0")
    _arrow(ax, 0.69, 0.35, 0.64, 0.33, "exclude", color="#DC2626", ly=-0.035)
    _arrow(ax, 0.835, 0.64, 0.87, 0.68)
    _arrow(ax, 0.835, 0.42, 0.87, 0.40)
    _arrow(ax, 0.835, 0.32, 0.87, 0.16)

    # Bottom provenance strip
    ax.text(
        0.5,
        0.022,
        "Clean-room rule (I7): Apache-2.0 core · Zero GPL linking (GVINS/FAST-LIO2/gnss_comm/evo quarantined) · Distinct from continuous-time gnssFGO",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#64748B",
    )
    fig.savefig(ASSETS / "architecture.svg")
    plt.close(fig)


def make_factor_graph_svg() -> None:
    fig, ax = plt.subplots(figsize=(10.0, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.96,
        "Sliding-Window Factor Graph Topology  ·  Window [k−2, k] & Woodbury Subset Downdate",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
    )

    xs = [0.22, 0.48, 0.74]
    y_pose, y_vel, y_bias, y_clk = 0.62, 0.40, 0.22, 0.80

    # Marginal prior
    _box(ax, 0.03, 0.51, 0.11, 0.22, "Prior", "Schur\nΛ̃_marg", "#E2E8F0", "#475569")
    ax.plot([0.14, xs[0] - 0.032], [0.62, y_pose], color="#475569", lw=1.6)

    # Edges between frames
    for i in range(2):
        # IMU factor
        ax.plot([xs[i] + 0.032, xs[i + 1] - 0.032], [y_pose, y_pose], color="#009E73", lw=2.2)
        ax.text(
            0.5 * (xs[i] + xs[i + 1]),
            y_pose + 0.045,
            "ImuFactor",
            ha="center",
            fontsize=7.5,
            color="#006B4E",
            fontweight="bold",
        )
        # Velocity link (visual tie to ImuFactor)
        ax.plot([xs[i] + 0.025, xs[i + 1] - 0.025], [y_vel, y_vel], color="#009E73", lw=1.0, ls=":")
        # Bias RW (explicit BetweenFactor, NOT CombinedImuFactor!)
        ax.plot([xs[i] + 0.026, xs[i + 1] - 0.026], [y_bias, y_bias], color="#E69F00", lw=1.8)
        ax.text(
            0.5 * (xs[i] + xs[i + 1]),
            y_bias - 0.045,
            "Bias RW (0.1× @ ALERT)",
            ha="center",
            fontsize=6.6,
            color="#9A6700",
        )
        # Clock RW
        ax.plot([xs[i] + 0.026, xs[i + 1] - 0.026], [y_clk, y_clk], color="#0072B2", lw=1.6)
        ax.text(
            0.5 * (xs[i] + xs[i + 1]),
            y_clk + 0.042,
            "Clock RW",
            ha="center",
            fontsize=7.0,
            color="#005282",
        )
        # Optional LiDAR delta
        ax.plot(
            [xs[i] + 0.022, xs[i + 1] - 0.022],
            [y_pose - 0.03, y_pose - 0.03],
            color="#64748B",
            lw=1.2,
            ls="--",
        )
        ax.text(
            0.5 * (xs[i] + xs[i + 1]),
            y_pose - 0.075,
            "KISS-ICP SE(3) (opt.)",
            ha="center",
            fontsize=6.3,
            color="#64748B",
        )

    # Nodes
    for i, x in enumerate(xs):
        lbl = f"k−{2 - i}" if i < 2 else "k"
        for y, sym, fc, ec in [
            (y_pose, f"X({lbl})", "#DBEAFE", "#0072B2"),
            (y_vel, f"V({lbl})", "#DCFCE7", "#009E73"),
            (y_bias, f"B({lbl})", "#FEF3C7", "#E69F00"),
            (y_clk, f"C({lbl})", "#E0F2FE", "#0284C7"),
        ]:
            c = Circle(
                (x, y),
                0.032 if sym.startswith("X") else 0.026,
                facecolor=fc,
                edgecolor=ec,
                lw=1.8,
                zorder=4,
            )
            ax.add_patch(c)
            ax.text(
                x,
                y,
                sym,
                ha="center",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color="#0F172A",
                zorder=5,
            )
        ax.plot([x, x], [y_bias + 0.026, y_vel - 0.026], color="#94A3B8", lw=0.9)
        ax.plot([x, x], [y_vel + 0.026, y_pose - 0.032], color="#94A3B8", lw=0.9)

    # Current-epoch GNSS satellite factors connected to BOTH X(k) and C(k)!
    sats = [
        (0.91, 0.78, "ρ₁ (clean)", "#0072B2", "-"),
        (0.91, 0.62, "ρ₂ (spoofed!)", "#DC2626", "--"),
        (0.91, 0.46, "Doppler₁", "#009E73", "-"),
    ]
    for sx, sy, slbl, col, ls in sats:
        rect = FancyBboxPatch(
            (sx - 0.055, sy - 0.035),
            0.11,
            0.07,
            boxstyle="round,pad=0.008",
            fc="#FEF2F2" if "spoof" in slbl else "#F8FAFC",
            ec=col,
            lw=1.5,
            ls=ls,
            zorder=4,
        )
        ax.add_patch(rect)
        ax.text(
            sx,
            sy,
            slbl,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=col,
            zorder=5,
        )
        if "Doppler" in slbl:
            ax.plot([xs[2] + 0.026, sx - 0.055], [y_vel, sy], color=col, lw=1.2, ls=ls)
            ax.plot([xs[2] + 0.026, sx - 0.055], [y_clk, sy], color=col, lw=0.9, ls=":")
        else:
            ax.plot([xs[2] + 0.032, sx - 0.055], [y_pose, sy], color=col, lw=1.4, ls=ls)
            ax.plot([xs[2] + 0.026, sx - 0.055], [y_clk, sy], color=col, lw=1.4, ls=ls)

    # Highlight joint (X_k, C_k) box for Woodbury
    jb = FancyBboxPatch(
        (0.695, 0.565),
        0.09,
        0.275,
        boxstyle="round,pad=0.008",
        fc="none",
        ec="#DC2626",
        lw=1.4,
        ls="-.",
        zorder=3,
    )
    ax.add_patch(jb)
    ax.text(
        0.74,
        0.892,
        "Joint (X_k, C_k)\nWoodbury P₀",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#DC2626",
        fontweight="bold",
    )

    ax.text(
        0.5,
        0.06,
        "Errata Fix #3 & #5 enforced: Joint (Pose3, Clock) marginal prevents VPL underbounding · Separate ImuFactor + Bias RW avoids double-counting",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#475569",
    )
    fig.savefig(ASSETS / "factor_graph.svg")
    plt.close(fig)


def make_synthetic_spoof_svg() -> None:
    res = run_synthetic_spoof_benchmark(seed=42)
    plt.style.use(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))

    # Panel A: 2D Trajectory
    ax = axes[0]
    ax.plot(res.gt_enu[:, 0], res.gt_enu[:, 1], color="#0F172A", lw=2.0, label="Ground truth")
    ax.plot(
        res.m0.est_enu[:, 0],
        res.m0.est_enu[:, 1],
        color="#D55E00",
        ls="--",
        lw=1.6,
        label=f"M0_l2 (ATE {res.m0.ate_h_m:.1f} m)",
    )
    ax.plot(
        res.m2.est_enu[:, 0],
        res.m2.est_enu[:, 1],
        color="#0072B2",
        lw=1.6,
        label=f"M2_araim ({res.m2.ate_h_m:.2f} m)",
    )
    ax.plot(
        res.m3.est_enu[:, 0],
        res.m3.est_enu[:, 1],
        color="#009E73",
        ls=":",
        lw=1.8,
        label=f"M3_hybrid ({res.m3.ate_h_m:.2f} m)",
    )
    i0 = int(res.spoof_start_s)
    ax.scatter(
        [res.gt_enu[i0, 0]],
        [res.gt_enu[i0, 1]],
        color="#DC2626",
        s=45,
        zorder=6,
        label="Spoof onset",
    )
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title("(a) Loop Trajectory Under Pull-Off")
    ax.legend(loc="lower left", fontsize=7.2)
    ax.set_aspect("equal", adjustable="datalim")

    # Panel B: Horizontal error vs HPL over time
    ax = axes[1]
    ax.axvspan(
        res.spoof_start_s, res.spoof_end_s, color="#FEE2E2", alpha=0.75, label="Spoof window"
    )
    ax.plot(res.t_s, res.m0.err_h, color="#D55E00", ls="--", lw=1.5, label="|e_H| M0_l2")
    ax.plot(res.t_s, res.m2.hpl, color="#0072B2", lw=1.6, label="HPL M2_araim")
    ax.plot(res.t_s, res.m3.hpl, color="#009E73", lw=1.6, label="HPL M3_hybrid")
    ax.plot(res.t_s, res.m3.err_h, color="#0F172A", lw=1.2, label="|e_H| M3_hybrid")
    ax.axhline(4.5, color="#64748B", ls="-.", lw=1.0, label="AL_H = 4.5 m")
    ax.set_ylim(0, max(12.0, min(28.0, float(np.max(res.m0.err_h)) * 1.1)))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Horizontal Error / HPL [m]")
    ax.set_title("(b) Error vs. Radial HPL Bound")
    ax.legend(loc="upper left", fontsize=6.7, ncol=2)

    # Panel C: Woodbury vs full re-solve latency
    ax = axes[2]
    counts, wood_ms, full_ms = res.woodbury_vs_full_ms
    ax.plot(counts, full_ms, "o-", color="#D55E00", lw=1.7, label="Full Hessian inverse")
    ax.plot(counts, wood_ms, "s-", color="#0072B2", lw=1.7, label="Woodbury downdate")
    ax.set_xlabel("Visible satellites (hypotheses)")
    ax.set_ylabel("Epoch monitor time [ms]")
    ax.set_title("(c) Woodbury vs. Full Re-Solve")
    ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        "SYNTHETIC 3D GNSS/Odometry Smoke Verification (Analytical Simulation — Real UrbanNav/Jammertest in M01–M06)",
        fontsize=9.2,
        color="#475569",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "synthetic_spoof_demo.svg")
    plt.close(fig)


def make_stanford_svg() -> None:
    plt.style.use(STYLE)
    m2_e, m2_pl, m3_e, m3_pl = [], [], [], []
    for seed in range(100, 125):
        r = run_synthetic_spoof_benchmark(seed=seed, include_speed_bench=False)
        m2_e.append(r.m2.err_h)
        m2_pl.append(r.m2.hpl)
        m3_e.append(r.m3.err_h)
        m3_pl.append(r.m3.hpl)

    al = 4.5
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharex=True, sharey=True)
    for ax, e_all, pl_all, title in [
        (axes[0], np.concatenate(m2_e), np.concatenate(m2_pl), "M2_araim (Static P_sat = 1e-5)"),
        (axes[1], np.concatenate(m3_e), np.concatenate(m3_pl), "M3_hybrid (Clamped Aid, s = 1.05)"),
    ]:
        e_clip = np.clip(e_all, 0, 8.0)
        pl_clip = np.clip(pl_all, 0, 8.0)
        hb = ax.hexbin(e_clip, pl_clip, gridsize=26, cmap="Blues", mincnt=1, bins="log")
        ax.plot([0, 8], [0, 8], color="#0F172A", lw=1.2, ls="--", label="e_H = HPL")
        ax.axvline(al, color="#DC2626", lw=1.1, ls=":")
        ax.axhline(al, color="#DC2626", lw=1.1, ls=":", label=f"AL_H = {al} m")

        # Shade HMI triangle (e > AL and PL < AL)
        poly = mpatches.Polygon(
            [[al, 0], [8, 0], [8, al], [al, al]], closed=True, fc="#FEE2E2", alpha=0.45, zorder=0
        )
        ax.add_patch(poly)

        avail = pl_all <= al
        nom = np.mean((e_all <= pl_all) & avail) * 100.0
        unav = np.mean(~avail) * 100.0
        mi = int(np.sum((e_all > pl_all) & avail))
        hmi = int(np.sum((e_all > al) & avail))
        ax.text(
            0.04,
            0.94,
            f"n = {e_all.size} epochs (25 seeds)\nNominal: {nom:.1f}%\nUnavailable: {unav:.1f}%\nMI: {mi}  |  HMI: {hmi}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CBD5E1", "alpha": 0.94},
        )
        ax.text(
            6.25,
            1.5,
            "HMI\nzone",
            ha="center",
            va="center",
            fontsize=7.5,
            color="#991B1B",
            fontweight="bold",
        )
        ax.set_xlim(0, 8.0)
        ax.set_ylim(0, 8.0)
        ax.set_xlabel("Horizontal Position Error |e_H| [m]")
        ax.set_title(title)
        fig.colorbar(hb, ax=ax, label="log10(epochs)", shrink=0.82)

    axes[0].set_ylabel("Horizontal Protection Level HPL [m]")
    axes[0].legend(loc="lower right", fontsize=7.2)
    fig.suptitle(
        "SYNTHETIC Stanford Integrity Preview (25 Seeds × 80 Epochs — Analytical Simulation, Not Certified Risk)",
        fontsize=9.2,
        color="#475569",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "stanford_synthetic_preview.svg")
    plt.close(fig)


def make_replay_gif() -> None:
    res = run_synthetic_spoof_benchmark(seed=42, include_speed_bench=False)
    plt.style.use(STYLE)
    frames: list[Image.Image] = []
    al = 4.5
    idxs = list(range(0, res.t_s.size, 2))

    for k in idxs:
        fig, (ax_map, ax_ts) = plt.subplots(
            1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.05, 1.15]}
        )
        fig.patch.set_facecolor("white")

        # Left: live trajectory + growing/color-coded HPL circle
        ax_map.plot(res.gt_enu[:, 0], res.gt_enu[:, 1], color="#CBD5E1", lw=1.4, label="Full loop")
        ax_map.plot(
            res.gt_enu[: k + 1, 0], res.gt_enu[: k + 1, 1], color="#0F172A", lw=1.8, label="GT"
        )
        ax_map.plot(
            res.m0.est_enu[: k + 1, 0],
            res.m0.est_enu[: k + 1, 1],
            color="#D55E00",
            ls="--",
            lw=1.6,
            label="M0_l2",
        )
        ax_map.plot(
            res.m3.est_enu[: k + 1, 0],
            res.m3.est_enu[: k + 1, 1],
            color="#009E73",
            lw=1.7,
            label="M3_hybrid",
        )

        hpl_k = float(res.m3.hpl[k])
        alarm_k = bool(res.m3.alarms[k])
        if alarm_k:
            col, state_txt = "#DC2626", "ALARM · EXCLUDING"
        elif hpl_k > 0.7 * al:
            col, state_txt = "#D97706", "CAUTION"
        else:
            col, state_txt = "#009E73", "NOMINAL"

        # Visually scale circle 2.2x so HPL dynamics are clearly legible on 140m loop
        vis_r = hpl_k * 2.2
        circ = Circle(
            (res.m3.est_enu[k, 0], res.m3.est_enu[k, 1]),
            vis_r,
            facecolor=col,
            edgecolor=col,
            alpha=0.22,
            lw=1.6,
        )
        ax_map.add_patch(circ)
        ax_map.scatter([res.m3.est_enu[k, 0]], [res.m3.est_enu[k, 1]], color=col, s=26, zorder=6)
        ax_map.set_xlim(-78, 78)
        ax_map.set_ylim(-14, 102)
        ax_map.set_aspect("equal")
        ax_map.set_xlabel("East [m]")
        ax_map.set_ylabel("North [m]")
        ax_map.set_title(f"t = {res.t_s[k]:.0f} s  |  {state_txt}", color=col, fontsize=9.2)
        ax_map.legend(loc="lower left", fontsize=6.6)

        # Right: error & HPL timeline
        ax_ts.axvspan(res.spoof_start_s, res.spoof_end_s, color="#FEE2E2", alpha=0.65)
        ax_ts.plot(
            res.t_s[: k + 1],
            res.m0.err_h[: k + 1],
            color="#D55E00",
            ls="--",
            lw=1.5,
            label="|e_H| M0_l2",
        )
        ax_ts.plot(res.t_s[: k + 1], res.m3.hpl[: k + 1], color="#009E73", lw=1.6, label="HPL M3")
        ax_ts.plot(
            res.t_s[: k + 1], res.m3.err_h[: k + 1], color="#0F172A", lw=1.3, label="|e_H| M3"
        )
        ax_ts.axhline(al, color="#64748B", ls="-.", lw=0.9, label="AL_H")
        ax_ts.set_xlim(0, float(res.t_s[-1]))
        ax_ts.set_ylim(0, 22.0)
        ax_ts.set_xlabel("Time [s]")
        ax_ts.set_ylabel("Error / HPL [m]")
        ax_ts.set_title("Synthetic Smoke Replay (circle 2.2× for visibility)", fontsize=8.8)
        ax_ts.legend(loc="upper left", fontsize=6.6, ncol=2)

        fig.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
        plt.close(fig)

    out_path = ASSETS / "spoof_replay_demo.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
        optimize=True,
    )


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    make_architecture_svg()
    make_factor_graph_svg()
    make_synthetic_spoof_svg()
    make_stanford_svg()
    make_replay_gif()
    print(f"Generated portfolio assets in {ASSETS}")


if __name__ == "__main__":
    main()
