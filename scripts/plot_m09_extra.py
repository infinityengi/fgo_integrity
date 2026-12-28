#!/usr/bin/env python3
"""Generate docs/assets/m09_whampoa_shinjuku_lidar.svg from M09 real-data summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"
M08_DIR = ROOT / "runs" / "m08_verified"
M09_DIR = ROOT / "runs" / "m09_extra"
OUT_SVG = ROOT / "docs" / "assets" / "m09_whampoa_shinjuku_lidar.svg"

# Okabe-Ito colorblind-safe palette
COLORS = {
    "m0_l2": "#000000",
    "m1_robust": "#E69F00",
    "m2_araim": "#56B4E9",
    "m3_hybrid": "#009E73",
    "degen_gated": "#0072B2",
    "degen_ungated": "#D55E00",
}
LABELS = {
    "m0_l2": "M0_l2",
    "m1_robust": "M1_robust",
    "m2_araim": "M2_araim",
    "m3_hybrid": "M3_hybrid",
}

TST_CLEAN = {"m2_araim": (16.59, 4.2), "m3_hybrid": (5.92, 96.7)}


def _lookup(rows: list[dict[str, Any]], sc: str, var: str) -> dict[str, Any] | None:
    for r in rows:
        if r.get("scenario") == sc and r.get("variant") == var and r.get("status") == "ok":
            return r
    return None


def main() -> int:
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)

    wh = json.loads((M09_DIR / "whampoa_summary.json").read_text(encoding="utf-8"))
    sh = json.loads((M09_DIR / "tokyo_shinjuku_summary.json").read_text(encoding="utf-8"))
    vl = json.loads((M09_DIR / "velodyne_20190428_summary.json").read_text(encoding="utf-8"))
    mk = json.loads((M08_DIR / "mongkok_summary.json").read_text(encoding="utf-8"))
    od = json.loads((M08_DIR / "tokyo_odaiba_summary.json").read_text(encoding="utf-8"))

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # --- Panel (a): Held-out Whampoa Deep-Urban-1 (I6, min 704 m) ---
    sc_list = ["zero_attack", "jt25_broadband_ramp"]
    sc_labels = ["Clean\n(zero_attack)", "JT25 Broadband\n(empirical RF)"]
    vars_order = ["m0_l2", "m1_robust", "m2_araim", "m3_hybrid"]
    x = np.arange(len(sc_list))
    w = 0.19
    for idx, v in enumerate(vars_order):
        vals = [float(_lookup(wh["runs"], sc, v)["ate_h_rmse_m"]) for sc in sc_list]  # type: ignore[index]
        bars = ax_a.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            color=COLORS[v],
            label=LABELS[v],
            edgecolor="white",
            linewidth=0.4,
        )
        for b, val in zip(bars, vals, strict=True):
            ax_a.text(
                b.get_x() + b.get_width() / 2,
                val + 1.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(sc_labels, fontsize=8.5)
    ax_a.set_ylabel("Horizontal ATE RMSE (m)")
    ax_a.set_ylim(0, 114)
    ax_a.set_title(
        "(a) Held-Out Whampoa (I6, min 704 m)\nM3: 91.4% / 90.4% CovH, 6 vs 336 HMI₁₅",
        fontsize=9.8,
    )
    ax_a.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)
    ax_a.grid(axis="y", alpha=0.3)

    # --- Panel (b): 5-route real-world zero-shot transfer ---
    mk_m2 = _lookup(mk["runs"], "zero_attack", "m2_araim")
    mk_m3 = _lookup(mk["runs"], "zero_attack", "m3_hybrid")
    wh_m2 = _lookup(wh["runs"], "zero_attack", "m2_araim")
    wh_m3 = _lookup(wh["runs"], "zero_attack", "m3_hybrid")
    od_m2 = _lookup(od["runs"], "zero_attack_gnss_only", "m2_araim")
    od_m3 = _lookup(od["runs"], "zero_attack_gnss_only", "m3_hybrid")
    sh_m2 = _lookup(sh["runs"], "zero_attack_gnss_only", "m2_araim")
    sh_m3 = _lookup(sh["runs"], "zero_attack_gnss_only", "m3_hybrid")

    cities = [
        "TST\n(HK, train)",
        "Whampoa\n(HK, I6)",
        "Mong Kok\n(HK, I6)",
        "Odaiba\n(TK, GNSS)",
        "Shinjuku\n(TK, GNSS)",
    ]
    xc = np.arange(len(cities))
    m2_rmse = [
        TST_CLEAN["m2_araim"][0],
        float(wh_m2["ate_h_rmse_m"]),  # type: ignore[index]
        float(mk_m2["ate_h_rmse_m"]),  # type: ignore[index]
        float(od_m2["ate_h_rmse_m"]),  # type: ignore[index]
        float(sh_m2["ate_h_rmse_m"]),  # type: ignore[index]
    ]
    m3_rmse = [
        TST_CLEAN["m3_hybrid"][0],
        float(wh_m3["ate_h_rmse_m"]),  # type: ignore[index]
        float(mk_m3["ate_h_rmse_m"]),  # type: ignore[index]
        float(od_m3["ate_h_rmse_m"]),  # type: ignore[index]
        float(sh_m3["ate_h_rmse_m"]),  # type: ignore[index]
    ]
    m2_cov = [
        TST_CLEAN["m2_araim"][1],
        100.0 * float(wh_m2["cov_h_full"]),  # type: ignore[index]
        100.0 * float(mk_m2["cov_h_full"]),  # type: ignore[index]
        100.0 * float(od_m2["cov_h_full"]),  # type: ignore[index]
        100.0 * float(sh_m2["cov_h_full"]),  # type: ignore[index]
    ]
    m3_cov = [
        TST_CLEAN["m3_hybrid"][1],
        100.0 * float(wh_m3["cov_h_full"]),  # type: ignore[index]
        100.0 * float(mk_m3["cov_h_full"]),  # type: ignore[index]
        100.0 * float(od_m3["cov_h_full"]),  # type: ignore[index]
        100.0 * float(sh_m3["cov_h_full"]),  # type: ignore[index]
    ]

    wc = 0.36
    ax_b.bar(xc - wc / 2, m2_rmse, width=wc, color=COLORS["m2_araim"], label="M2 H-RMSE")
    ax_b.bar(xc + wc / 2, m3_rmse, width=wc, color=COLORS["m3_hybrid"], label="M3 H-RMSE")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cities, fontsize=7.6)
    ax_b.set_ylabel("Clean H-RMSE (m)")
    ax_b.set_ylim(0, 42)
    ax_b.set_title(
        "(b) 5-Route Zero-Shot Transfer\nClean H-RMSE (bars) & CovH (markers)",
        fontsize=9.8,
    )
    ax_b.grid(axis="y", alpha=0.3)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(xc - wc / 2, m2_cov, "o", color="#004C7A", ms=5.5, label="M2 CovH (%)")
    ax_b2.plot(xc + wc / 2, m3_cov, "s", color="#005A40", ms=5.5, label="M3 CovH (%)")
    ax_b2.axhline(95.0, color="#666666", ls=":", lw=1.0, label="95% target")
    ax_b2.set_ylabel("Horizontal Coverage (%)", color="#333333")
    ax_b2.set_ylim(0.0, 124.0)

    hb1, lb1 = ax_b.get_legend_handles_labels()
    hb2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=6.4, ncol=2, frameon=True)

    # --- Panel (c): Real Velodyne HDL-32E ICP + lambda_min gate ablation ---
    vl_specs = [
        ("gnss_only", "m3_hybrid", "GNSS+IMU\n(lidar=0)", "#7F7F7F"),
        ("real_lidar", "m3_hybrid", "Real LiDAR\n(λ_min≥50)", COLORS["m3_hybrid"]),
        ("real_lidar_degen_gated", "m3_hybrid", "Degen Gated\n(54/54 rej)", COLORS["degen_gated"]),
        (
            "real_lidar_degen_ungated",
            "m3_hybrid",
            "Degen Ungated\n(thresh=0)",
            COLORS["degen_ungated"],
        ),
    ]
    xv = np.arange(len(vl_specs))
    v_rmse = [float(_lookup(vl["runs"], sc, var)["ate_h_rmse_m"]) for sc, var, _, _ in vl_specs]  # type: ignore[index]
    v_hpl = [float(_lookup(vl["runs"], sc, var)["med_hpl_m"]) for sc, var, _, _ in vl_specs]  # type: ignore[index]
    v_cols = [c for _, _, _, c in vl_specs]

    bars_c = ax_c.bar(
        xv - 0.18,
        v_rmse,
        width=0.34,
        color=v_cols,
        edgecolor="white",
        linewidth=0.4,
        label="H-RMSE (m)",
    )
    bars_h = ax_c.bar(
        xv + 0.18,
        v_hpl,
        width=0.34,
        color=v_cols,
        alpha=0.42,
        edgecolor="#333333",
        linewidth=0.5,
        hatch="//",
        label="HPL med (m)",
    )
    for b, val in zip(bars_c, v_rmse, strict=True):
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            val + 1.0,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    for b, val in zip(bars_h, v_hpl, strict=True):
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            val + 1.0,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#333333",
        )
    ax_c.set_xticks(xv)
    ax_c.set_xticklabels([lbl for _, _, lbl, _ in vl_specs], fontsize=7.6)
    ax_c.set_ylabel("Meters (m)")
    ax_c.set_ylim(0, 62)
    ax_c.set_title(
        "(c) Real Velodyne HDL-32E ICP (Data20190428)\n467/467 Scans, r=0.997, λ_min med=208.7",
        fontsize=9.8,
    )
    ax_c.legend(loc="upper left", fontsize=7.2, frameon=True)
    ax_c.grid(axis="y", alpha=0.3)

    fig.tight_layout(w_pad=2.0)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SVG, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_SVG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
