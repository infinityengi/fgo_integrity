#!/usr/bin/env python3
"""Plot M06.2 500-seed local tail-bound sweep (docs/assets/m06_tail_bounds_500seed.svg)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"
SCENARIO_COLORS = {
    "broadband_jam": "#0072B2",
    "gradual_pulloff": "#D55E00",
}
SCENARIO_LABELS = {
    "broadband_jam": "broadband_jam (500 seeds)",
    "gradual_pulloff": "gradual_pulloff (500 seeds, val-jittered)",
}


def _cp_upper(k: float, n: float, alpha: float = 0.05) -> float:
    if n <= 0.0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.isf(alpha, k + 1.0, max(1e-9, n - k)))


def make_tail_bounds_svg(bench_dir: Path, out_svg: Path) -> None:
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)

    all_runs: list[dict[str, Any]] = json.loads(
        (bench_dir / "all_runs.json").read_text(encoding="utf-8")
    )
    by_sc: dict[str, list[dict[str, Any]]] = {}
    for row in all_runs:
        if row.get("variant") != "m3_hybrid":
            continue
        by_sc.setdefault(str(row["scenario"]), []).append(row)
    for rows in by_sc.values():
        rows.sort(key=lambda r: int(r["seed"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # Panel (a): Empirical 500-seed H-RMSE & H-Coverage scatter/distribution.
    for sc, rows in sorted(by_sc.items()):
        rmses = np.array([float(r["ate_h_rmse_m"]) for r in rows], dtype=np.float64)
        covs = np.array([100.0 * float(r["cov_h_full"]) for r in rows], dtype=np.float64)
        col = SCENARIO_COLORS.get(sc, "#009E73")
        lbl = SCENARIO_LABELS.get(sc, sc)
        ax1.scatter(rmses, covs, s=11, alpha=0.45, color=col, edgecolors="none", label=lbl)
        ax1.axvline(float(np.median(rmses)), color=col, ls="--", lw=1.0, alpha=0.8)
    ax1.axhline(95.0, color="#334155", ls=":", lw=1.0, label="95% reference")
    ax1.set_xlabel("Full-Route Horizontal ATE RMSE [m]")
    ax1.set_ylabel("Horizontal HPL Coverage [%]")
    ax1.set_title("(a) 500-Seed M3_hybrid Accuracy vs. Coverage")
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel (b): Cumulative 95% Clopper-Pearson upper HMI tail bound (AL_H=15 m).
    sample_grid = [1, 2, 5, 10, 20, 40, 80, 120, 200, 300, 400, 500]
    for sc, rows in sorted(by_sc.items()):
        ns = [n for n in sample_grid if n <= len(rows)]
        raw_hi = []
        neff_hi = []
        for n in ns:
            sub = rows[:n]
            k_hmi = sum(float(r["st_u_hmi"]) for r in sub)
            n_ep = sum(float(r["n_epochs"]) for r in sub)
            n_eff = sum(float(r["cov_h_full_n_eff"] or 1.0) for r in sub)
            scale = n_eff / max(1.0, n_ep)
            raw_hi.append(max(1e-6, _cp_upper(k_hmi, n_ep, alpha=0.05)))
            neff_hi.append(max(1e-6, _cp_upper(k_hmi * scale, n_eff, alpha=0.05)))
        col = SCENARIO_COLORS.get(sc, "#009E73")
        ax2.plot(ns, raw_hi, color=col, lw=1.8, marker="o", ms=3.5, label=f"{sc} (raw 95% CP)")
        ax2.plot(
            ns,
            neff_hi,
            color=col,
            ls="--",
            lw=1.35,
            marker="s",
            ms=3.0,
            alpha=0.85,
            label=f"{sc} (IPS n_eff)",
        )

    ax2.set_yscale("log")
    ax2.set_xlabel("Cumulative Number of Seeds (N)")
    ax2.set_ylabel("95% One-Sided Upper HMI Rate Bound (AL_H = 15 m)")
    ax2.set_title("(b) Empirical Tail-Bound Tightening (Raw vs. IPS n_eff)")
    ax2.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(
        "M06.2 Local 500-Seed Sweep — Real UrbanNav-HK Medium-Urban-1 (786,000 M3_hybrid Epochs)",
        fontsize=10.6,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(pad=1.0)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot M06.2 500-seed tail-bound SVG.")
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "runs" / "m06_500seed")
    parser.add_argument(
        "--out-svg", type=Path, default=ROOT / "docs" / "assets" / "m06_tail_bounds_500seed.svg"
    )
    args = parser.parse_args()
    make_tail_bounds_svg(args.bench_dir, args.out_svg)
    print(f"Wrote SVG: {args.out_svg}")


if __name__ == "__main__":
    main()
