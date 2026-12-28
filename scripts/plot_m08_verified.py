#!/usr/bin/env python3
"""Generate docs/assets/m08_ood_and_jt25_verified.svg from M08 real-data summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fgo_integrity.benchmark import load_run_series

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"
M08_DIR = ROOT / "runs" / "m08_verified"
OUT_SVG = ROOT / "docs" / "assets" / "m08_ood_and_jt25_verified.svg"

# Okabe-Ito colorblind-safe palette
COLORS = {
    "m0_l2": "#000000",
    "m1_robust": "#E69F00",
    "m2_araim": "#56B4E9",
    "m3_hybrid": "#009E73",
    "err": "#D55E00",
    "hpl": "#0072B2",
    "cn0": "#CC79A7",
}
LABELS = {
    "m0_l2": "M0_l2",
    "m1_robust": "M1_robust",
    "m2_araim": "M2_araim",
    "m3_hybrid": "M3_hybrid",
}

# Tsim Sha Tsui clean reference values from M06.1 (docs/results.md)
TST_CLEAN = {
    "m0_l2": (23.37, None),
    "m1_robust": (7.11, None),
    "m2_araim": (16.59, 4.2),
    "m3_hybrid": (5.92, 96.7),
}


def _lookup(rows: list[dict[str, Any]], sc: str, var: str) -> dict[str, Any] | None:
    for r in rows:
        if r.get("scenario") == sc and r.get("variant") == var and r.get("status") == "ok":
            return r
    return None


def main() -> int:
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)

    mk = json.loads((M08_DIR / "mongkok_summary.json").read_text(encoding="utf-8"))
    tk = json.loads((M08_DIR / "tokyo_odaiba_summary.json").read_text(encoding="utf-8"))
    jt_cal = json.loads((M08_DIR / "jt25_calibration_summary.json").read_text(encoding="utf-8"))

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # --- Panel (a): Held-out Mong Kok (I6) clean + empirical jt25_* H-RMSE ---
    sc_list = ["zero_attack", "jt25_broadband_ramp", "jt25_meaconing_pulloff", "gradual_pulloff"]
    sc_labels = ["Clean", "JT25\nbroadband", "JT25\nmeaconing", "Gradual\npull-off"]
    vars_order = ["m0_l2", "m1_robust", "m2_araim", "m3_hybrid"]
    x = np.arange(len(sc_list))
    w = 0.19
    for idx, v in enumerate(vars_order):
        vals = []
        for sc in sc_list:
            row = _lookup(mk["runs"], sc, v)
            vals.append(float(row["ate_h_rmse_m"]) if row else np.nan)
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
            if np.isnan(val):
                ax_a.text(
                    b.get_x() + b.get_width() / 2,
                    1.0,
                    "×",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#B00020",
                )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(sc_labels, fontsize=8.5)
    ax_a.set_ylabel("Horizontal ATE RMSE (m)")
    ax_a.set_title(
        "(a) Held-Out Mong Kok (I6, min 1.61 km)\nZero Retraining, Frozen ONNX + s", fontsize=10
    )
    ax_a.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)
    ax_a.grid(axis="y", alpha=0.3)

    # --- Panel (b): Real FGI Jammertest 2025 static RF replay (jam_146) ---
    sess = jt_cal["sessions"]["jam_146"]
    cn0_ts = np.asarray(sess["cn0_timeseries_step5"], dtype=np.float64)
    atk0, atk1 = sess["attack_window_rel_s"]
    jt_jsonl = M08_DIR / "jt25_replay" / "jam_146__m3_hybrid.jsonl"
    jt_gt = ROOT / "data" / "mcap" / "fgi_jammertest_2025" / "jt25_jam_146_gt_enu.tum"
    ser = load_run_series(jt_jsonl, jt_gt, max_dt_s=0.5)

    ax_b.axvspan(atk0, atk1, color="#FEE0D2", alpha=0.55, label="50 W PRN jam")
    ax_b.semilogy(
        ser.t_rel, np.maximum(ser.err_h, 0.1), color=COLORS["err"], lw=1.1, label="M3 |e_H| (m)"
    )
    ax_b.semilogy(
        ser.t_rel,
        np.maximum(ser.hpl, 0.1),
        color=COLORS["hpl"],
        lw=1.2,
        ls="--",
        label="M3 HPL (m)",
    )
    ax_b.set_xlabel("Session time (s)")
    ax_b.set_ylabel("Error / HPL (m, log scale)")
    ax_b.set_ylim(0.1, 3000.0)
    ax_b.set_title(
        "(b) Real FGI JT25 Test 1.4.6 (Live RF)\n0 HMI, 89.2% CovH, M2 crashed (22→1 sat)",
        fontsize=10,
    )
    ax_b.grid(True, alpha=0.3, which="both")

    ax_b2 = ax_b.twinx()
    ax_b2.plot(
        cn0_ts[:, 0], cn0_ts[:, 1], color=COLORS["cn0"], lw=1.2, alpha=0.85, label="C/N0 (dB-Hz)"
    )
    ax_b2.set_ylabel("Median C/N0 (dB-Hz)", color=COLORS["cn0"])
    ax_b2.tick_params(axis="y", labelcolor=COLORS["cn0"])
    ax_b2.set_ylim(10.0, 50.0)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0, frameon=True)

    # --- Panel (c): Cross-city generalization (Clean H-RMSE & CovH) ---
    cities = ["TST\n(HK, train/val)", "Mong Kok\n(HK, OOD I6)", "Odaiba\n(Tokyo, GNSS)"]
    xc = np.arange(len(cities))
    mk_m2 = _lookup(mk["runs"], "zero_attack", "m2_araim")
    mk_m3 = _lookup(mk["runs"], "zero_attack", "m3_hybrid")
    tk_m2 = _lookup(tk["runs"], "zero_attack_gnss_only", "m2_araim")
    tk_m3 = _lookup(tk["runs"], "zero_attack_gnss_only", "m3_hybrid")

    m2_rmse = [
        TST_CLEAN["m2_araim"][0],
        float(mk_m2["ate_h_rmse_m"]) if mk_m2 else np.nan,
        float(tk_m2["ate_h_rmse_m"]) if tk_m2 else np.nan,
    ]
    m3_rmse = [
        TST_CLEAN["m3_hybrid"][0],
        float(mk_m3["ate_h_rmse_m"]) if mk_m3 else np.nan,
        float(tk_m3["ate_h_rmse_m"]) if tk_m3 else np.nan,
    ]
    m2_cov = [
        TST_CLEAN["m2_araim"][1],
        100.0 * float(mk_m2["cov_h_full"]) if mk_m2 else np.nan,
        100.0 * float(tk_m2["cov_h_full"]) if tk_m2 else np.nan,
    ]
    m3_cov = [
        TST_CLEAN["m3_hybrid"][1],
        100.0 * float(mk_m3["cov_h_full"]) if mk_m3 else np.nan,
        100.0 * float(tk_m3["cov_h_full"]) if tk_m3 else np.nan,
    ]

    wc = 0.34
    ax_c.bar(xc - wc / 2, m2_rmse, width=wc, color=COLORS["m2_araim"], label="M2_araim RMSE")
    ax_c.bar(xc + wc / 2, m3_rmse, width=wc, color=COLORS["m3_hybrid"], label="M3_hybrid RMSE")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cities, fontsize=8.5)
    ax_c.set_ylabel("Clean H-RMSE (m)")
    ax_c.set_ylim(0.0, 36.0)
    ax_c.set_title(
        "(c) Cross-City Zero-Shot Transfer\nClean H-RMSE (bars) & CovH (markers)", fontsize=10
    )
    ax_c.grid(axis="y", alpha=0.3)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(xc - wc / 2, m2_cov, "o", color="#004C7A", ms=6, label="M2 CovH (%)")
    ax_c2.plot(xc + wc / 2, m3_cov, "s", color="#005A40", ms=6, label="M3 CovH (%)")
    ax_c2.axhline(95.0, color="#666666", ls=":", lw=1.0, label="95% target")
    ax_c2.set_ylabel("Horizontal Coverage (%)", color="#333333")
    ax_c2.set_ylim(0.0, 122.0)

    hc1, lc1 = ax_c.get_legend_handles_labels()
    hc2, lc2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(hc1 + hc2, lc1 + lc2, loc="upper left", fontsize=6.6, ncol=2, frameon=True)

    fig.tight_layout(w_pad=2.0)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SVG, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_SVG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
