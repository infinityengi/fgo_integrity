#!/usr/bin/env python3
"""Generate M07 SVG (error/HPL & delay) and animated real-data replay GIF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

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


def build_error_hpl_delay_svg(data: M07DataBundle, out_svg: Path) -> None:
    """Write 2-panel SVG: real gradual_pulloff |e_H| vs HPL and Tier 2 delay/HPL."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    ref_key = "m3_hybrid" if "m3_hybrid" in data.pulloff_series else next(iter(data.pulloff_series))
    ref = data.pulloff_series[ref_key]
    atk_lo, atk_hi = ATTACK_WINDOW_S
    if float(ref.t_rel.max()) >= atk_lo:
        ax1.axvspan(
            atk_lo,
            min(atk_hi, float(ref.t_rel.max())),
            color="#FEE2E2",
            alpha=0.65,
            label="Attack [150, 350] s",
        )

    for v in VARIANT_ORDER:
        if v not in data.pulloff_series:
            continue
        s = data.pulloff_series[v]
        color = "#004D38" if v == "m3_hybrid" else VARIANT_COLORS[v]
        lw = 1.45 if v == "m3_hybrid" else 1.05
        alpha = 0.98 if v == "m3_hybrid" else (0.90 if v == "m0_l2" else 0.72)
        ax1.plot(
            s.t_rel,
            s.err_h,
            color=color,
            lw=lw,
            alpha=alpha,
            zorder=4 if v == "m3_hybrid" else 2,
            label=f"{VARIANT_LABELS[v]} |e_H|",
        )

    if "m2_araim" in data.pulloff_series:
        s2 = data.pulloff_series["m2_araim"]
        ax1.plot(
            s2.t_rel,
            s2.hpl,
            color=VARIANT_COLORS["m2_araim"],
            ls="--",
            lw=1.15,
            alpha=0.85,
            zorder=3,
            label="M2_araim HPL",
        )
    if "m3_hybrid" in data.pulloff_series:
        s3 = data.pulloff_series["m3_hybrid"]
        ax1.plot(
            s3.t_rel,
            s3.hpl,
            color=VARIANT_COLORS["m3_hybrid"],
            ls="--",
            lw=1.65,
            alpha=0.95,
            zorder=3,
            label="M3_hybrid HPL",
        )
        ax1.fill_between(s3.t_rel, 0.0, s3.hpl, color=VARIANT_COLORS["m3_hybrid"], alpha=0.10)

    ax1.axhline(AL_H_URBAN_M, color="#334155", ls=":", lw=1.2, label="AL_H = 15 m")
    ymax = max(40.0, float(np.nanpercentile(ref.err_h, 98)) * 2.2)
    ax1.set_ylim(0.0, min(85.0, ymax))
    ax1.set_xlabel("Relative Time [s]")
    ax1.set_ylabel("Horizontal Error / HPL [m]")
    ax1.set_title("(a) Gradual Pull-Off Replay (UrbanNav-HK Medium-Urban-1)")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.9)

    t2_map = {(str(r.get("scenario")), str(r.get("variant"))): r for r in data.tier2_rows}
    scenarios = [s for s in TIER2_ORDER if (s, "m3_hybrid") in t2_map]
    if not scenarios:
        scenarios = sorted(
            {str(r.get("scenario")) for r in data.tier2_rows if r.get("variant") == "m3_hybrid"}
        )

    if scenarios:
        x = np.arange(len(scenarios), dtype=np.float64)
        delays, d_lo, d_hi, hpl_m2, hpl_m3 = [], [], [], [], []
        for sc in scenarios:
            r3 = t2_map.get((sc, "m3_hybrid"), {})
            r2 = t2_map.get((sc, "m2_araim"), {})
            dm = float(r3.get("detection_delay_s_mean") or 0.0)
            lo = float(
                r3.get("detection_delay_s_ci95_lo")
                if r3.get("detection_delay_s_ci95_lo") is not None
                else dm
            )
            hi = float(
                r3.get("detection_delay_s_ci95_hi")
                if r3.get("detection_delay_s_ci95_hi") is not None
                else dm
            )
            delays.append(dm)
            d_lo.append(max(0.0, dm - lo))
            d_hi.append(max(0.0, hi - dm))
            hpl_m2.append(float(r2.get("med_hpl_m_median") or r2.get("med_hpl_m_mean") or 0.0))
            hpl_m3.append(float(r3.get("med_hpl_m_median") or r3.get("med_hpl_m_mean") or 0.0))

        w = 0.34
        ax2.bar(
            x - 0.18,
            delays,
            width=w,
            color="#CC79A7",
            edgecolor="white",
            yerr=[d_lo, d_hi],
            capsize=3,
            error_kw={"lw": 0.9, "ecolor": "#334155"},
            label="M3_hybrid Delay [s] (95% t-CI)",
        )
        ax2.set_ylabel("Mean Detection Delay [s]", color="#7A345C")
        ax2.set_xticks(x)
        ax2.set_xticklabels([SCENARIO_SHORT.get(s, s) for s in scenarios], rotation=18, ha="right")
        ax2.set_ylim(0.0, max(20.0, max(delays) * 1.45 + max(d_hi)))

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.bar(
            x + 0.16,
            hpl_m2,
            width=0.17,
            color=VARIANT_COLORS["m2_araim"],
            edgecolor="white",
            label="M2_araim Med HPL [m]",
        )
        ax2b.bar(
            x + 0.33,
            hpl_m3,
            width=0.17,
            color=VARIANT_COLORS["m3_hybrid"],
            edgecolor="white",
            label="M3_hybrid Med HPL [m]",
        )
        ax2b.axhline(AL_H_URBAN_M, color="#334155", ls=":", lw=1.1, label="AL_H = 15 m")
        ax2b.set_ylabel("Median HPL [m]", color="#005A8C")
        ax2b.set_ylim(0.0, max(20.0, max(hpl_m3) * 1.45))

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8)
    else:
        ax2.text(
            0.5, 0.5, "No Tier 2 summary rows", ha="center", va="center", transform=ax2.transAxes
        )

    ax2.set_title(
        "(b) Tier 2 (20-Seed): Delay & Median HPL\n*jt25_bb* = parametric_escape_hatch (D11)",
        fontsize=9.2,
    )
    fig.tight_layout(pad=1.0)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg")
    plt.close(fig)


def _sample_replay_indices(t_rel: np.ndarray, target_frames: int) -> list[int]:
    n = int(t_rel.size)
    if n <= target_frames:
        return list(range(n))
    lo = int(np.searchsorted(t_rel, 20.0))
    hi = int(np.searchsorted(t_rel, 760.0))
    hi = max(lo + 1, min(n - 1, hi))
    a1 = np.linspace(lo, min(hi, int(np.searchsorted(t_rel, 140.0))), 14, dtype=int)
    a2 = np.linspace(
        int(np.searchsorted(t_rel, 140.0)),
        min(hi, int(np.searchsorted(t_rel, 380.0))),
        38,
        dtype=int,
    )
    a3 = np.linspace(
        min(hi, int(np.searchsorted(t_rel, 380.0))), hi, max(8, target_frames - 50), dtype=int
    )
    merged = sorted({int(i) for i in np.concatenate([a1, a2, a3]) if 0 <= i < n})
    if len(merged) <= target_frames:
        return merged
    pick = np.linspace(0, len(merged) - 1, target_frames, dtype=int)
    return [merged[int(i)] for i in pick]


def _plot_enu_trail_and_marker(
    ax: plt.Axes,
    pos: np.ndarray,
    idx: int,
    *,
    tail_len: int,
    color: str,
    ls: str,
    lw_old: float,
    lw_new: float,
    marker: str,
    marker_size: float,
    label: str,
    zorder: int,
) -> None:
    tail_start = max(0, idx - tail_len)
    if tail_start > 0:
        ax.plot(
            pos[: tail_start + 1, 0],
            pos[: tail_start + 1, 1],
            color=color,
            ls=ls,
            lw=lw_old,
            alpha=0.30,
            zorder=max(1, zorder - 3),
        )
    ax.plot(
        pos[tail_start : idx + 1, 0],
        pos[tail_start : idx + 1, 1],
        color=color,
        ls=ls,
        lw=lw_new,
        alpha=0.96,
        label=label,
        zorder=zorder - 1,
    )
    ax.scatter(
        [float(pos[idx, 0])],
        [float(pos[idx, 1])],
        s=marker_size,
        c=color,
        marker=marker,
        edgecolors="white",
        linewidths=0.45 if marker_size >= 40 else 0.3,
        zorder=zorder + 2,
    )


def _render_replay_gif_frames(data: M07DataBundle, n_frames: int) -> list[Image.Image]:
    apply_style()
    ref = data.pulloff_series["m3_hybrid"]
    m0 = data.pulloff_series["m0_l2"]
    m2 = data.pulloff_series["m2_araim"]
    indices = _sample_replay_indices(ref.t_rel, n_frames)

    # Identify highest-elevation satellite at attack onset as nominal spoof target.
    ep0 = int(np.searchsorted(ref.t_rel, ATTACK_WINDOW_S[0]))
    cands = [s for s in data.skyplot_by_epoch.get(ep0, []) if not bool(s["excluded"])]
    target_key = None
    if cands:
        best = max(cands, key=lambda s: float(s["el_rad"]))
        target_key = (int(best["sys"]), int(best["prn"]))

    fig = plt.figure(figsize=(9.6, 4.2), dpi=96)
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.15, 1.25, 0.95],
        left=0.06,
        right=0.97,
        top=0.80,
        bottom=0.14,
        wspace=0.30,
    )
    ax_xy = fig.add_subplot(gs[0, 0])
    ax_tl = fig.add_subplot(gs[0, 1])
    ax_sky = fig.add_subplot(gs[0, 2], projection="polar")

    frames: list[Image.Image] = []
    for idx in indices:
        t_cur = float(ref.t_rel[idx])
        in_atk = ATTACK_WINDOW_S[0] <= t_cur <= ATTACK_WINDOW_S[1]
        ring_color = "#DC2626" if in_atk else "#009E73"
        ax_xy.cla()
        ax_tl.cla()
        ax_sky.cla()

        _plot_enu_trail_and_marker(
            ax_xy,
            ref.gt_pos,
            idx,
            tail_len=60,
            color="#0F172A",
            ls="-",
            lw_old=0.9,
            lw_new=1.5,
            marker="*",
            marker_size=70,
            label="GT",
            zorder=6,
        )
        _plot_enu_trail_and_marker(
            ax_xy,
            m0.est_pos,
            idx,
            tail_len=60,
            color=VARIANT_COLORS["m0_l2"],
            ls="-",
            lw_old=0.8,
            lw_new=1.2,
            marker="o",
            marker_size=22,
            label="M0",
            zorder=4,
        )
        _plot_enu_trail_and_marker(
            ax_xy,
            m2.est_pos,
            idx,
            tail_len=60,
            color=VARIANT_COLORS["m2_araim"],
            ls="--",
            lw_old=0.85,
            lw_new=1.35,
            marker="o",
            marker_size=22,
            label="M2",
            zorder=5,
        )
        _plot_enu_trail_and_marker(
            ax_xy,
            ref.est_pos,
            idx,
            tail_len=60,
            color=VARIANT_COLORS["m3_hybrid"],
            ls="-",
            lw_old=0.95,
            lw_new=1.75,
            marker="o",
            marker_size=45,
            label="M3",
            zorder=7,
        )
        cx, cy = float(ref.est_pos[idx, 0]), float(ref.est_pos[idx, 1])
        hpl_now = float(ref.hpl[idx])
        ax_xy.add_patch(
            mpatches.Circle(
                (cx, cy),
                min(hpl_now, 45.0),
                fill=True,
                facecolor=ring_color,
                alpha=0.18,
                edgecolor=ring_color,
                lw=1.4,
            )
        )
        span = 65.0
        ax_xy.set_xlim(cx - span, cx + span)
        ax_xy.set_ylim(cy - span, cy + span)
        ax_xy.set_aspect("equal", adjustable="box")
        ax_xy.set_xlabel("East [m]", fontsize=8)
        ax_xy.set_ylabel("North [m]", fontsize=8)
        ax_xy.set_title("Local ENU + M3 HPL Ring", fontsize=8.8)
        ax_xy.legend(loc="upper left", fontsize=6.5, ncol=2)

        ax_tl.axvspan(ATTACK_WINDOW_S[0], ATTACK_WINDOW_S[1], color="#FEE2E2", alpha=0.7)
        ax_tl.plot(
            m0.t_rel[: idx + 1],
            m0.err_h[: idx + 1],
            color=VARIANT_COLORS["m0_l2"],
            lw=1.0,
            alpha=0.88,
            label="M0 |e|",
        )
        ax_tl.plot(
            ref.t_rel[: idx + 1],
            ref.err_h[: idx + 1],
            color=VARIANT_COLORS["m3_hybrid"],
            lw=1.45,
            label="M3 |e|",
        )
        ax_tl.plot(
            ref.t_rel[: idx + 1],
            ref.hpl[: idx + 1],
            color=VARIANT_COLORS["m3_hybrid"],
            ls="--",
            lw=1.2,
            label="M3 HPL",
        )
        ax_tl.axhline(AL_H_URBAN_M, color="#334155", ls=":", lw=1.0)
        ax_tl.axvline(t_cur, color=ring_color, lw=1.1)
        ax_tl.set_xlim(float(ref.t_rel[0]), float(ref.t_rel[-1]))
        ax_tl.set_ylim(0.0, 55.0)
        ax_tl.set_xlabel("Time [s]", fontsize=8)
        ax_tl.set_ylabel("Error / HPL [m]", fontsize=8)
        ax_tl.set_title("Horizontal Error vs HPL", fontsize=8.8)
        ax_tl.legend(loc="upper right", fontsize=6.5)
        status = "ATTACK" if in_atk else "CLEAN"
        ax_tl.text(
            0.03,
            0.92,
            f"t={t_cur:5.1f}s  [{status}]\n|e_H|={ref.err_h[idx]:4.1f}m  HPL={hpl_now:4.1f}m",
            transform=ax_tl.transAxes,
            va="top",
            fontsize=6.8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CBD5E1"},
        )

        ax_sky.set_theta_zero_location("N")
        ax_sky.set_theta_direction(-1)
        ax_sky.set_ylim(0, 90)
        ax_sky.set_yticks([30, 60])
        ax_sky.set_yticklabels(["60°", "30°"], fontsize=6.2)
        ax_sky.tick_params(axis="x", labelsize=6.5)
        sats = data.skyplot_by_epoch.get(idx, [])
        for sat in sats:
            r = 90.0 - float(np.degrees(float(sat["el_rad"])))
            az = float(sat["az_rad"])
            is_tgt = in_atk and target_key == (int(sat["sys"]), int(sat["prn"]))
            if is_tgt:
                ax_sky.scatter([az], [r], s=70, c="#DC2626", marker="X", zorder=5)
            elif bool(sat["excluded"]):
                ax_sky.scatter([az], [r], s=36, c="#94A3B8", marker="o", zorder=3)
            else:
                ax_sky.scatter(
                    [az],
                    [r],
                    s=42,
                    c=[float(sat["cn0_dbhz"])],
                    cmap="viridis",
                    vmin=18,
                    vmax=48,
                    zorder=4,
                )
        ax_sky.set_title("GNSS Skyplot (C/N0)", fontsize=8.8, pad=10)

        fig.suptitle(
            "UrbanNav-HK Medium-Urban-1 (Tsim Sha Tsui) — Real GNSS/IMU Gradual Pull-Off Replay",
            fontsize=10.5,
            fontweight="bold",
            y=0.95,
        )
        rgb = fig_to_rgb_array(fig)
        frames.append(Image.fromarray(rgb, mode="RGB"))

    plt.close(fig)
    return frames


def _build_pinned_palette(sample_frame: Image.Image, colors: int) -> Image.Image:
    """Build a quantized palette with exact brand colors pinned for crisp GIF contrast."""
    pinned_rgb = [
        (255, 255, 255),  # canvas white
        (15, 23, 42),  # GT / dark slate
        (213, 94, 0),  # M0 #D55E00 vermilion
        (0, 114, 178),  # M2 #0072B2 deep Okabe-Ito blue
        (0, 158, 115),  # M3 #009E73 solid green
        (220, 38, 38),  # attack red #DC2626
        (254, 226, 226),  # attack band #FEE2E2
    ]
    base = sample_frame.quantize(
        colors=max(8, colors - len(pinned_rgb)),
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    raw_pal = base.getpalette() or []
    n_base = min(len(raw_pal) // 3, colors - len(pinned_rgb))
    merged: list[int] = []
    for r, g, b in pinned_rgb:
        merged.extend([r, g, b])
    merged.extend(raw_pal[: n_base * 3])
    merged.extend([0] * (768 - len(merged)))
    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(merged[:768])
    return pal_img


def _save_quantized_gif(
    frames: list[Image.Image], out_gif: Path, colors: int, duration_ms: int
) -> int:
    mid_idx = len(frames) // 2
    pal_img = _build_pinned_palette(frames[mid_idx], colors)
    q_frames = [im.quantize(palette=pal_img, dither=Image.Dither.NONE) for im in frames]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    q_frames[0].save(
        out_gif,
        format="GIF",
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return int(out_gif.stat().st_size)


def build_urbannav_replay_gif(data: M07DataBundle, out_gif: Path) -> None:
    """Render and quantize the real UrbanNav replay GIF strictly under 2.0 MB."""
    frames = _render_replay_gif_frames(data, n_frames=70)
    size_bytes = _save_quantized_gif(frames, out_gif, colors=96, duration_ms=110)
    if size_bytes >= 1_950_000:
        pick = np.linspace(0, len(frames) - 1, 56, dtype=int)
        frames_small = [frames[int(i)] for i in pick]
        size_bytes = _save_quantized_gif(frames_small, out_gif, colors=64, duration_ms=130)
    if size_bytes >= 2_000_000:
        raise RuntimeError(f"Replay GIF exceeds 2.0 MB limit ({size_bytes} bytes): {out_gif}")
