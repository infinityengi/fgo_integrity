#!/usr/bin/env python3
"""Render exact 75.0 s (1125 frames @ 15 fps, 1280x720 H.264) demo reel via ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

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
    fig_to_rgb_array,
)

VIDEO_W = 1280
VIDEO_H = 720
VIDEO_FPS = 15
TOTAL_FRAMES = 75 * VIDEO_FPS  # 1125 frames = exact 75.0 s
FIG_SIZE = (VIDEO_W / 100.0, VIDEO_H / 100.0)


def _with_progress_bar(base: NDArray[np.uint8], frame_idx: int) -> bytes:
    """Copy base RGB frame and stamp a thin bottom progress bar."""
    out = base.copy()
    bar_h = 8
    y0 = VIDEO_H - bar_h
    out[y0:, :, :] = np.array([30, 41, 59], dtype=np.uint8)
    fill_w = round((frame_idx + 1) * VIDEO_W / TOTAL_FRAMES)
    fill_w = max(1, min(VIDEO_W, fill_w))
    out[y0:, :fill_w, :] = np.array([0, 158, 115], dtype=np.uint8)
    return out.tobytes()


def _card_base(
    title: str,
    subtitle: str,
    bullets: list[str],
    *,
    footer: str,
    accent: str = "#009E73",
    dark: bool = False,
) -> NDArray[np.uint8]:
    fig = plt.figure(figsize=FIG_SIZE, dpi=100)
    bg = "#0F172A" if dark else "#FFFFFF"
    sub_fg = "#CBD5E1" if dark else "#475569"
    body_fg = "#E2E8F0" if dark else "#1E293B"
    fig.patch.set_facecolor(bg)
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.90), 1.0, 0.10, transform=fig.transFigure, facecolor="#0F172A", edgecolor="none"
        )
    )
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.89), 1.0, 0.01, transform=fig.transFigure, facecolor=accent, edgecolor="none"
        )
    )
    fig.text(0.05, 0.95, title, fontsize=22, fontweight="bold", color="#FFFFFF", va="center")
    fig.text(0.05, 0.82, subtitle, fontsize=14, color=sub_fg, va="center")
    for i, item in enumerate(bullets):
        fig.text(0.06, 0.71 - i * 0.115, f"•  {item}", fontsize=14.2, color=body_fg, va="top")
    fig.text(0.05, 0.06, footer, fontsize=10.5, color=sub_fg)
    rgb = fig_to_rgb_array(fig)
    plt.close(fig)
    if rgb.shape != (VIDEO_H, VIDEO_W, 3):
        raise RuntimeError(f"Expected frame {(VIDEO_H, VIDEO_W, 3)}, got {rgb.shape}")
    return rgb


def _act3_ablation_base(data: M07DataBundle) -> NDArray[np.uint8]:
    apply_style()
    fig = plt.figure(figsize=FIG_SIZE, dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.90), 1.0, 0.10, transform=fig.transFigure, facecolor="#0F172A", edgecolor="none"
        )
    )
    fig.add_artist(
        mpatches.Rectangle(
            (0.0, 0.89), 1.0, 0.01, transform=fig.transFigure, facecolor="#0072B2", edgecolor="none"
        )
    )
    fig.text(
        0.05,
        0.95,
        "Act 3 — Tier 2 20-Seed Ablation & Stanford Integrity Summary",
        fontsize=20,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
    )

    ax = fig.add_axes([0.07, 0.18, 0.52, 0.62])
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
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_SHORT[s] for s in TIER2_ORDER], fontsize=10.5)
    ax.set_ylabel("Mean H-RMSE [m]", fontsize=11)
    ax.set_title("20-Seed Attacked H-RMSE (±95% Student-t CI)", fontsize=12)
    ax.legend(ncol=2, fontsize=9.5)

    stats = [
        "Clean H-RMSE: M3 5.92 m\n  (M1 7.11, M2 16.59, M0 23.37)",
        "Clean CovH: M3 96.7% / 0 HMI\n  (vs M2 4.2% / 219 HMI)",
        "20-seed Atk (n=62,880, n_eff=5,951):\n  97.66% cov • 75 vs 19,923 HMI",
        "500-seed bb_jam (M06.2): 0 HMI₁₅\n  95% bound: 7.62e-6 raw",
        "Mong Kok / Whampoa (OOD):\n  emp. JT25 HMI cut 3.6× / 56×",
        "Tokyo zero-shot (--use-imu 0):\n  Odaiba 99.4% / Shinjuku 97.9% (0 HMI)",
    ]
    for i, line in enumerate(stats):
        fig.text(
            0.615, 0.77 - i * 0.105, line, fontsize=10.6, color="#0F172A", va="top", linespacing=1.3
        )
    fig.text(
        0.05,
        0.06,
        "TST Medium-Urban-1 bars (M06.1; *D11 parametric)  •  D16–D17 OOD & empirical FGI JT25 verified zero-shot",
        fontsize=10.2,
        color="#475569",
    )
    rgb = fig_to_rgb_array(fig)
    plt.close(fig)
    return rgb


def _stream_act2_replay(
    data: M07DataBundle,
    stdin_pipe: subprocess.Popen[bytes],
    start_frame: int,
) -> int:
    assert stdin_pipe.stdin is not None
    apply_style()
    ref = data.pulloff_series["m3_hybrid"]
    m0 = data.pulloff_series["m0_l2"]
    m2 = data.pulloff_series["m2_araim"]
    n_unique = 160  # 160 * 3 = 480 frames = 32.0 s (10 s -> 42 s)
    indices = np.linspace(0, int(ref.t_rel.size) - 1, n_unique, dtype=int)

    ep0 = int(np.searchsorted(ref.t_rel, ATTACK_WINDOW_S[0]))
    cands = [s for s in data.skyplot_by_epoch.get(ep0, []) if not bool(s["excluded"])]
    target_key = (
        (
            int(max(cands, key=lambda s: float(s["el_rad"]))["sys"]),
            int(max(cands, key=lambda s: float(s["el_rad"]))["prn"]),
        )
        if cands
        else None
    )

    fig = plt.figure(figsize=FIG_SIZE, dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.15, 1.30, 0.92],
        left=0.05,
        right=0.97,
        top=0.79,
        bottom=0.14,
        wspace=0.28,
    )
    ax_xy = fig.add_subplot(gs[0, 0])
    ax_tl = fig.add_subplot(gs[0, 1])
    ax_sky = fig.add_subplot(gs[0, 2], projection="polar")

    frame_idx = start_frame
    for ep_i in indices:
        idx = int(ep_i)
        t_cur = float(ref.t_rel[idx])
        in_atk = ATTACK_WINDOW_S[0] <= t_cur <= ATTACK_WINDOW_S[1]
        ring_color = "#DC2626" if in_atk else "#009E73"
        ax_xy.cla()
        ax_tl.cla()
        ax_sky.cla()

        ax_xy.plot(
            ref.gt_pos[: idx + 1, 0], ref.gt_pos[: idx + 1, 1], color="#0F172A", lw=1.4, label="GT"
        )
        ax_xy.plot(
            m0.est_pos[: idx + 1, 0],
            m0.est_pos[: idx + 1, 1],
            color=VARIANT_COLORS["m0_l2"],
            lw=1.1,
            alpha=0.8,
            label="M0_l2",
        )
        ax_xy.plot(
            m2.est_pos[: idx + 1, 0],
            m2.est_pos[: idx + 1, 1],
            color=VARIANT_COLORS["m2_araim"],
            lw=1.1,
            alpha=0.8,
            label="M2_araim",
        )
        ax_xy.plot(
            ref.est_pos[: idx + 1, 0],
            ref.est_pos[: idx + 1, 1],
            color=VARIANT_COLORS["m3_hybrid"],
            lw=1.7,
            label="M3_hybrid",
        )
        cx, cy = float(ref.est_pos[idx, 0]), float(ref.est_pos[idx, 1])
        hpl_now = float(ref.hpl[idx])
        ax_xy.add_patch(
            mpatches.Circle(
                (cx, cy),
                min(hpl_now, 45.0),
                facecolor=ring_color,
                alpha=0.18,
                edgecolor=ring_color,
                lw=1.6,
            )
        )
        ax_xy.set_xlim(cx - 65.0, cx + 65.0)
        ax_xy.set_ylim(cy - 65.0, cy + 65.0)
        ax_xy.set_aspect("equal", adjustable="box")
        ax_xy.set_xlabel("East [m]")
        ax_xy.set_ylabel("North [m]")
        ax_xy.set_title("Local ENU + M3 HPL Ring")
        ax_xy.legend(loc="upper left", fontsize=7.8, ncol=2)

        ax_tl.axvspan(ATTACK_WINDOW_S[0], ATTACK_WINDOW_S[1], color="#FEE2E2", alpha=0.7)
        ax_tl.plot(
            m0.t_rel[: idx + 1],
            m0.err_h[: idx + 1],
            color=VARIANT_COLORS["m0_l2"],
            lw=1.1,
            alpha=0.75,
            label="M0 |e_H|",
        )
        ax_tl.plot(
            ref.t_rel[: idx + 1],
            ref.err_h[: idx + 1],
            color=VARIANT_COLORS["m3_hybrid"],
            lw=1.6,
            label="M3 |e_H|",
        )
        ax_tl.plot(
            ref.t_rel[: idx + 1],
            ref.hpl[: idx + 1],
            color=VARIANT_COLORS["m3_hybrid"],
            ls="--",
            lw=1.35,
            label="M3 HPL",
        )
        ax_tl.axhline(AL_H_URBAN_M, color="#334155", ls=":", lw=1.1, label="AL_H=15m")
        ax_tl.axvline(t_cur, color=ring_color, lw=1.2)
        ax_tl.set_xlim(float(ref.t_rel[0]), float(ref.t_rel[-1]))
        ax_tl.set_ylim(0.0, 55.0)
        ax_tl.set_xlabel("Relative Time [s]")
        ax_tl.set_ylabel("Error / HPL [m]")
        ax_tl.set_title("Horizontal Error vs Protected Bound")
        ax_tl.legend(loc="upper right", fontsize=7.8, ncol=2)
        tag = "ATTACK ACTIVE" if in_atk else "NOMINAL"
        ax_tl.text(
            0.03,
            0.93,
            f"t={t_cur:5.1f} s  [{tag}]\n|e_H|={ref.err_h[idx]:4.1f} m  HPL={hpl_now:4.1f} m",
            transform=ax_tl.transAxes,
            va="top",
            fontsize=8.4,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CBD5E1"},
        )

        ax_sky.set_theta_zero_location("N")
        ax_sky.set_theta_direction(-1)
        ax_sky.set_ylim(0, 90)
        ax_sky.set_yticks([30, 60])
        ax_sky.set_yticklabels(["60°", "30°"], fontsize=7.5)
        for sat in data.skyplot_by_epoch.get(idx, []):
            r = 90.0 - float(np.degrees(float(sat["el_rad"])))
            az = float(sat["az_rad"])
            if in_atk and target_key == (int(sat["sys"]), int(sat["prn"])):
                ax_sky.scatter([az], [r], s=95, c="#DC2626", marker="X", zorder=5)
            elif bool(sat["excluded"]):
                ax_sky.scatter([az], [r], s=48, c="#94A3B8", marker="o", zorder=3)
            else:
                ax_sky.scatter(
                    [az],
                    [r],
                    s=58,
                    c=[float(sat["cn0_dbhz"])],
                    cmap="viridis",
                    vmin=18,
                    vmax=48,
                    zorder=4,
                )
        ax_sky.set_title("Real GNSS Skyplot (C/N0)", pad=12)

        fig.suptitle(
            "Act 2 — UrbanNav-HK Medium-Urban-1 (Tsim Sha Tsui) • Gradual Pull-Off Replay (Seed 42)",
            fontsize=14.5,
            fontweight="bold",
            y=0.955,
        )
        fig.text(
            0.05,
            0.045,
            "Red X = spoof target satellite  •  Grey = excluded obs  •  Green/Red ring = M3_hybrid HPL",
            fontsize=9.2,
            color="#475569",
        )
        rgb = fig_to_rgb_array(fig)
        for _ in range(3):
            stdin_pipe.stdin.write(_with_progress_bar(rgb, frame_idx))
            frame_idx += 1
        # Clear bottom caption text objects added each loop to prevent overdraw.
        for txt in list(fig.texts):
            if txt.get_text().startswith("Red X"):
                txt.remove()

    plt.close(fig)
    return frame_idx


def build_demo_75s_mp4(data: M07DataBundle, out_mp4: Path, ffmpeg_bin: str) -> None:
    """Pipe exactly 1125 raw RGB24 frames (75.0 s @ 15 fps) to ffmpeg libx264."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_W}x{VIDEO_H}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "22",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        frame_idx = 0
        # Act 1 (0-10 s, 150 frames): Title & Architecture
        act1 = _card_base(
            "fgo_integrity — 75 s Portfolio Demo Reel",
            "Clean-Room Discrete Fixed-Lag GNSS/IMU Factor Graph + Woodbury ARAIM (v1.0.0 + D16–D18)",
            [
                "Four strictly separated variants: M0_l2, M1_robust (IRLS), M2_araim, M3_hybrid (ONNX)",
                "Joint (Pose3, Clock) Woodbury downdates (I2 < 1e-9) & radial HPL = hypot(PL_E, PL_N)",
                "Monotone-clamped Student-t ONNX uncertainty + frozen split-conformal s ≥ 1.0 (I3, I5)",
                "1,404 real runs: 5 urban routes (HK/Tokyo), live FGI JT25, Velodyne ICP & GVINS (I8 exact)",
            ],
            footer="Om Prakash Sahu • RWTH Aachen University • Apache-2.0 • Civil defensive research only",
            dark=True,
        )
        for _ in range(150):
            proc.stdin.write(_with_progress_bar(act1, frame_idx))
            frame_idx += 1

        # Act 2 (10-42 s, 480 frames): Real animated replay
        frame_idx = _stream_act2_replay(data, proc, frame_idx)

        # Act 3 (42-54 s, 180 frames): Tier 2 Ablation & Stanford summary
        act3 = _act3_ablation_base(data)
        for _ in range(180):
            proc.stdin.write(_with_progress_bar(act3, frame_idx))
            frame_idx += 1

        # Act 4 (54-66 s, 180 frames): Mandatory Failure Modes & Honest Caveats
        act4 = _card_base(
            "Act 4 — Mandatory Failure Modes & Honest Caveats",
            "Transparent limits across simulated faults, OOD canyons, live RF & real LiDAR",
            [
                "FM1 slow ramp (no LiDAR): absorbed in clock; real Velodyne ICP cuts H-RMSE 3.1× (10.65 m)",
                "FM2 persistent fault (140 s > lag): M3 12.73 m atk RMSE, 12 HMI₁₅ (20× fewer than M2)",
                "FM3 starvation (< 5 sats): pl_max=200 m sentinel; M2 crashed on live JT25 jam_146",
                "Honest caveats: Mong Kok 71.5% OOD cov; live JT25 0% avail; σ inflation AUC = 0.470",
            ],
            footer="D16–D18 closed D11/D12 zero-shot  •  Real Velodyne adds 8 HMI₁₅ without LiDAR conformal recalibration",
            accent="#D55E00",
        )
        for _ in range(180):
            proc.stdin.write(_with_progress_bar(act4, frame_idx))
            frame_idx += 1

        # Act 5 (66-75 s, 135 frames): Verified Real-World Suite & Reproducibility
        act5 = _card_base(
            "Act 5 — Verified Real-World Suite & Reproducibility",
            "1,404 real runs (M06–M09): I3=I4=I5=NaN=0 • Bit-exact I8 SHA-256 • Apache-2.0 (I7)",
            [
                "D16: Held-out Mong Kok (1.61 km, 19.3 m), live FGI JT25 (0 HMI), Tokyo Odaiba (99.4% cov)",
                "D17: Whampoa (704 m, 56× fewer HMI), Shinjuku (97.9% cov), Velodyne 10 Hz ICP (54/54 gated)",
                "D18: Real GVINS complex_environment.bag (17G→22.6 MiB MCAP, SPP med_h=2.81 m, liblz4)",
                "github.com/infinityengi/fgo_integrity  •  infinityengi.github.io/fgo_integrity",
            ],
            footer="Next: LiDAR-aware conformal recalibration & fused σ/HPL detector  •  Reproducible via scripts/",
            accent="#0072B2",
            dark=True,
        )
        for _ in range(135):
            proc.stdin.write(_with_progress_bar(act5, frame_idx))
            frame_idx += 1

        if frame_idx != TOTAL_FRAMES:
            raise RuntimeError(f"Expected {TOTAL_FRAMES} video frames, wrote {frame_idx}.")
    finally:
        proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with {ret}:\n{stderr_out[-1200:]}")
