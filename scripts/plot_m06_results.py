#!/usr/bin/env python3
"""Generate publication-grade M06 benchmark SVGs under docs/assets/.

Produces four vector figures:
1. ``m06_ablation_matrix.svg`` — Tier 1 8-scenario H-RMSE + Tier 2 20-seed H-RMSE/Coverage CIs
2. ``m06_stanford_grid.svg`` — 2x2 real-data Stanford integrity grid (M2 vs M3, Clean vs Attacked)
3. ``m06_failure_modes.svg`` — 3-panel Mandatory Failure Modes (FM1, FM2, FM3 < 5 sats)
4. ``m06_roc_calibration.svg`` — Pure-NumPy ROC/AUC + Reliability Calibration & NLL summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml  # type: ignore[import-untyped]

from fgo_integrity.benchmark import load_run_series

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"

VARIANT_ORDER = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
VARIANT_LABELS = {
    "m0_l2": "M0_l2",
    "m1_robust": "M1_robust",
    "m2_araim": "M2_araim",
    "m3_hybrid": "M3_hybrid",
}
VARIANT_COLORS = {
    "m0_l2": "#D55E00",
    "m1_robust": "#E69F00",
    "m2_araim": "#0072B2",
    "m3_hybrid": "#009E73",
}
SCENARIO_SHORT = {
    "zero_attack": "clean",
    "broadband_jam": "bb_jam",
    "swept_jam": "swp_jam",
    "instant_jump": "jump",
    "gradual_pulloff": "pulloff",
    "clock_push": "clk_push",
    "jt25_broadband_ramp": "jt25_bb*",
    "jt25_meaconing_pulloff": "jt25_meac*",
}


def _apply_style() -> None:
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)


def make_ablation_matrix_svg(
    tier1_rows: list[dict[str, Any]],
    tier2_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.0, 4.1), gridspec_kw={"width_ratios": [1.65, 1.0, 0.95]}
    )

    # Panel (a): Tier 1 8-scenario H-RMSE grouped bars.
    scenarios_present = [
        s for s in SCENARIO_SHORT if any(r.get("scenario") == s for r in tier1_rows)
    ]
    if not scenarios_present:
        scenarios_present = sorted({str(r["scenario"]) for r in tier1_rows})
    t1_map = {(str(r["scenario"]), str(r["variant"])): r for r in tier1_rows}

    x = np.arange(len(scenarios_present), dtype=np.float64)
    width = 0.19
    for idx, v in enumerate(VARIANT_ORDER):
        vals = [
            float(t1_map[(s, v)]["ate_h_rmse_m"])
            if (s, v) in t1_map and t1_map[(s, v)].get("ate_h_rmse_m") is not None
            else 0.0
            for s in scenarios_present
        ]
        offset = (idx - 1.5) * width
        ax1.bar(
            x + offset,
            vals,
            width=width,
            color=VARIANT_COLORS[v],
            label=VARIANT_LABELS[v],
            edgecolor="white",
            linewidth=0.4,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [SCENARIO_SHORT.get(s, s) for s in scenarios_present], rotation=24, ha="right"
    )
    ax1.set_ylabel("Horizontal ATE RMSE [m]")
    ax1.set_ylim(0.0, 29.0)
    ax1.set_title("(a) Tier 1 Canonical Matrix (Full Route)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5)

    # Panel (b): Tier 2 20-seed H-RMSE mean +- 95% t-CI.
    t2_scenarios = sorted({str(r["scenario"]) for r in tier2_rows})
    t2_map = {(str(r["scenario"]), str(r["variant"])): r for r in tier2_rows}
    x2 = np.arange(len(t2_scenarios), dtype=np.float64)
    for idx, v in enumerate(VARIANT_ORDER):
        means = []
        err_lo = []
        err_hi = []
        for s in t2_scenarios:
            rec = t2_map.get((s, v))
            if rec is None or rec.get("ate_h_rmse_m_mean") is None:
                means.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
                continue
            m = float(rec["ate_h_rmse_m_mean"])
            lo = float(rec["ate_h_rmse_m_ci95_lo"])
            hi = float(rec["ate_h_rmse_m_ci95_hi"])
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
        offset = (idx - 1.5) * width
        ax2.bar(
            x2 + offset,
            means,
            width=width,
            color=VARIANT_COLORS[v],
            yerr=[err_lo, err_hi],
            capsize=2.2,
            error_kw={"lw": 0.9, "ecolor": "#1E293B"},
            edgecolor="white",
            linewidth=0.4,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([SCENARIO_SHORT.get(s, s) for s in t2_scenarios], rotation=20, ha="right")
    ax2.set_ylabel("20-Seed H-RMSE [m] (±95% t-CI)")
    ax2.set_title("(b) Tier 2 20-Seed Accuracy")

    # Panel (c): Tier 2 20-seed H-Coverage (M2_araim vs M3_hybrid).
    w3 = 0.34
    for idx, v in enumerate(("m2_araim", "m3_hybrid")):
        means_c = []
        err_lo_c = []
        err_hi_c = []
        for s in t2_scenarios:
            rec = t2_map.get((s, v))
            if rec is None or rec.get("cov_h_full_mean") is None:
                means_c.append(0.0)
                err_lo_c.append(0.0)
                err_hi_c.append(0.0)
                continue
            m = 100.0 * float(rec["cov_h_full_mean"])
            lo = 100.0 * float(rec["cov_h_full_ci95_lo"])
            hi = 100.0 * float(rec["cov_h_full_ci95_hi"])
            means_c.append(m)
            err_lo_c.append(max(0.0, m - lo))
            err_hi_c.append(max(0.0, hi - m))
        offset = (idx - 0.5) * w3
        ax3.bar(
            x2 + offset,
            means_c,
            width=w3,
            color=VARIANT_COLORS[v],
            label=VARIANT_LABELS[v],
            yerr=[err_lo_c, err_hi_c],
            capsize=2.4,
            error_kw={"lw": 0.9, "ecolor": "#1E293B"},
            edgecolor="white",
            linewidth=0.4,
        )
    ax3.axhline(95.0, color="#DC2626", ls="--", lw=1.1, label="Nominal 95%")
    ax3.set_xticks(x2)
    ax3.set_xticklabels([SCENARIO_SHORT.get(s, s) for s in t2_scenarios], rotation=20, ha="right")
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("H-Coverage |e_H| ≤ HPL [%]")
    ax3.set_title("(c) Tier 2 20-Seed Coverage")
    ax3.legend(loc="center right", fontsize=7.4)

    fig.suptitle(
        "M06 Real-Data Ablation Matrix · UrbanNav-HK Medium-Urban-1 (*jt25 = parametric escape hatch, D11)",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _load_stanford_points(
    bench_dir: Path,
    gt_tum: Path,
    *,
    tier: str,
    scenario: str | None,
    variant: str,
) -> tuple[np.ndarray, np.ndarray]:
    runs_dir = bench_dir / "runs"
    jobs_path = bench_dir / "jobs.jsonl"
    err_list: list[np.ndarray] = []
    pl_list: list[np.ndarray] = []
    for raw in jobs_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        job = json.loads(raw)
        if bool(job.get("is_probe", False)):
            continue
        if str(job["tier"]) != tier or str(job["variant"]) != variant:
            continue
        if scenario is not None and str(job["scenario"]) != scenario:
            continue
        jsonl_path = runs_dir / f"{job['job_id']}.jsonl"
        if not jsonl_path.exists():
            continue
        s = load_run_series(jsonl_path, gt_tum)
        err_list.append(s.err_h)
        pl_list.append(s.hpl)
    if not err_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.concatenate(err_list), np.concatenate(pl_list)


def make_stanford_grid_svg(
    bench_dir: Path,
    gt_tum: Path,
    roc_cal: dict[str, Any],
    out_path: Path,
) -> None:
    _apply_style()
    al_u = float(roc_cal.get("al_h_urban_m", 15.0))
    al_t = float(roc_cal.get("al_h_tight_m", 3.0))
    lim = 45.0

    panels = [
        ("m2_araim", "tier1", "zero_attack", "stanford_pooled_clean", "M2_araim · Clean"),
        ("m3_hybrid", "tier1", "zero_attack", "stanford_pooled_clean", "M3_hybrid · Clean"),
        (
            "m2_araim",
            "tier2",
            None,
            "stanford_pooled_tier2_attacked",
            "M2_araim · Pooled 20-Seed Attacked",
        ),
        (
            "m3_hybrid",
            "tier2",
            None,
            "stanford_pooled_tier2_attacked",
            "M3_hybrid · Pooled 20-Seed Attacked",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2), sharex=True, sharey=True)
    for ax, (variant, tier, sc, summary_key, title) in zip(axes.flat, panels, strict=True):
        err_all, pl_all = _load_stanford_points(
            bench_dir, gt_tum, tier=tier, scenario=sc, variant=variant
        )
        if err_all.size > 0:
            hb = ax.hexbin(
                np.clip(err_all, 0.0, lim),
                np.clip(pl_all, 0.0, lim),
                gridsize=30,
                cmap="Blues",
                mincnt=1,
                bins="log",
            )
            fig.colorbar(hb, ax=ax, label="log10(epochs)", shrink=0.82)

        ax.plot([0, lim], [0, lim], color="#0F172A", lw=1.2, ls="--", label="e_H = HPL")
        ax.axvline(al_u, color="#DC2626", lw=1.2, ls=":", label=f"AL_H urban ({al_u:.0f} m)")
        ax.axhline(al_u, color="#DC2626", lw=1.2, ls=":")
        ax.axvline(al_t, color="#7C3AED", lw=0.9, ls="-.", label=f"AL_H tight ({al_t:.0f} m)")
        ax.axhline(al_t, color="#7C3AED", lw=0.9, ls="-.")

        hmi_poly = mpatches.Polygon(
            [[al_u, 0], [lim, 0], [lim, al_u], [al_u, al_u]],
            closed=True,
            fc="#FEE2E2",
            alpha=0.42,
            zorder=0,
        )
        ax.add_patch(hmi_poly)

        stats = roc_cal.get(summary_key, {}).get(variant, {})
        st_u = stats.get("stanford_urban", {})
        ci = stats.get("coverage_ci", {})
        if st_u and ci:
            rate = 100.0 * float(ci.get("rate", 0.0))
            r_lo = 100.0 * float(ci.get("ci_raw_lo", 0.0))
            r_hi = 100.0 * float(ci.get("ci_raw_hi", 0.0))
            n_eff = float(ci.get("n_eff", 0.0))
            n_lo = 100.0 * float(ci.get("ci_neff_lo", 0.0))
            n_hi = 100.0 * float(ci.get("ci_neff_hi", 0.0))
            n_tot = int(st_u.get("n_total", 0))
            box_txt = (
                f"n={n_tot:,} | n_eff={n_eff:.0f}\n"
                f"Cov: {rate:.1f}% (raw [{r_lo:.1f},{r_hi:.1f}], n_eff [{n_lo:.1f},{n_hi:.1f}])\n"
                f"NO:{st_u.get('no', 0):,}  SU_s:{st_u.get('su_safe', 0):,}  SU_a:{st_u.get('su_above_al', 0):,}\n"
                f"MI:{st_u.get('mi', 0):,}  HMI:{st_u.get('hmi', 0):,}"
            )
            ax.text(
                0.03,
                0.97,
                box_txt,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=6.9,
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CBD5E1", "alpha": 0.94},
            )
        ax.text(
            0.78,
            0.14,
            "HMI\n(urban)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.3,
            color="#991B1B",
            fontweight="bold",
        )
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(title)

    axes[1, 0].set_xlabel("Horizontal Position Error |e_H| [m]")
    axes[1, 1].set_xlabel("Horizontal Position Error |e_H| [m]")
    axes[0, 0].set_ylabel("Horizontal Protection Level HPL [m]")
    axes[1, 0].set_ylabel("Horizontal Protection Level HPL [m]")
    axes[0, 0].legend(loc="lower right", fontsize=6.7)

    fig.suptitle(
        "M06 Real-Data Stanford Integrity Grid · UrbanNav-HK Medium-Urban-1 (Clopper–Pearson 95% CIs)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_failure_modes_svg(
    bench_dir: Path,
    gt_tum: Path,
    out_path: Path,
) -> None:
    _apply_style()
    runs_dir = bench_dir / "runs"
    jobs_path = bench_dir / "jobs.jsonl"
    jobs = [
        json.loads(raw)
        for raw in jobs_path.read_text(encoding="utf-8").splitlines()
        if raw.strip() and not bool(json.loads(raw).get("is_probe", False))
    ]

    fm_specs = [
        (
            "fm_coordinated_slow_pulloff",
            "FM1: Coordinated Slow Pull-Off\n(No LiDAR Anchor / Degenerate)",
        ),
        (
            "fm_persistent_gt_lag",
            "FM2: Persistent Single-Sat Fault\n(140 s > 10 s Smoother Lag L)",
        ),
        (
            "fm_starvation_lt5",
            "FM3: Satellite Starvation\n(< 5 Active Satellites)",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for ax, (sc_name, title) in zip(axes, fm_specs, strict=True):
        sc_jobs = {
            str(j["variant"]): j
            for j in jobs
            if str(j["tier"]) == "tier3" and str(j["scenario"]) == sc_name
        }
        t0_atk: float | None = None
        t1_atk: float | None = None
        for j in sc_jobs.values():
            if j.get("attack_start_s") is not None and j.get("attack_end_s") is not None:
                t0_atk = float(j["attack_start_s"])
                t1_atk = float(j["attack_end_s"])
                break
        if t0_atk is not None and t1_atk is not None:
            ax.axvspan(t0_atk, t1_atk, color="#FEE2E2", alpha=0.65, label="Fault window")

        if "m0_l2" in sc_jobs:
            s0 = load_run_series(runs_dir / f"{sc_jobs['m0_l2']['job_id']}.jsonl", gt_tum)
            ax.plot(
                s0.t_rel, s0.err_h, color=VARIANT_COLORS["m0_l2"], ls="--", lw=1.1, label="|e_H| M0"
            )
        if "m2_araim" in sc_jobs:
            s2 = load_run_series(runs_dir / f"{sc_jobs['m2_araim']['job_id']}.jsonl", gt_tum)
            ax.plot(s2.t_rel, s2.err_h, color=VARIANT_COLORS["m2_araim"], lw=1.2, label="|e_H| M2")
        if "m3_hybrid" in sc_jobs:
            s3 = load_run_series(runs_dir / f"{sc_jobs['m3_hybrid']['job_id']}.jsonl", gt_tum)
            ax.plot(s3.t_rel, s3.err_h, color="#0F172A", lw=1.35, label="|e_H| M3")
            ax.plot(
                s3.t_rel,
                np.clip(s3.hpl, 0.0, 120.0),
                color=VARIANT_COLORS["m3_hybrid"],
                lw=1.35,
                alpha=0.85,
                label="HPL M3",
            )
            if sc_name == "fm_starvation_lt5":
                ax2 = ax.twinx()
                ax2.plot(
                    s3.t_rel,
                    s3.num_pr,
                    color="#7C3AED",
                    ls=":",
                    lw=1.2,
                    label="num_pr (M3)",
                )
                ax2.axhline(5.0, color="#7C3AED", ls="-.", lw=0.7, alpha=0.5)
                ax2.set_ylabel("Active PR sats", color="#7C3AED", fontsize=8.0)
                ax2.tick_params(axis="y", labelcolor="#7C3AED", labelsize=7.5)
                ax2.set_ylim(0, 15)
                ax2.spines["top"].set_visible(False)

        ax.set_xlim(100.0, 420.0)
        ax.set_ylim(0.0, 105.0)
        ax.set_xlabel("Relative Time [s]")
        ax.set_title(title, fontsize=9.4)
        ax.legend(loc="upper left", fontsize=6.6, ncol=2)

    axes[0].set_ylabel("Horizontal Error / HPL [m] (HPL clipped @120 m)")
    fig.suptitle(
        "M06 Mandatory Failure Modes · Real UrbanNav-HK Medium-Urban-1 Replay",
        fontsize=10.3,
        fontweight="bold",
        color="#0F172A",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_roc_calibration_svg(
    roc_cal: dict[str, Any],
    hybrid_config_path: Path | None,
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Pure-NumPy ROC curves for max_ss_ratio and chi2_stat.
    roc_data = roc_cal.get("roc", {})
    for variant, color in (
        ("m2_araim", VARIANT_COLORS["m2_araim"]),
        ("m3_hybrid", VARIANT_COLORS["m3_hybrid"]),
    ):
        v_roc = roc_data.get(variant, {})
        for score_key, ls, label_short in (
            ("max_ss_ratio", "-", "SS ratio"),
            ("chi2_stat", "--", "chi2"),
        ):
            rec = v_roc.get(score_key, {})
            fpr = rec.get("fpr", [])
            tpr = rec.get("tpr", [])
            auc = rec.get("auc")
            if fpr and tpr and auc is not None:
                ax_roc.plot(
                    fpr,
                    tpr,
                    color=color,
                    ls=ls,
                    lw=1.7,
                    label=f"{VARIANT_LABELS[variant]} {label_short} (AUC={float(auc):.3f})",
                )
    ax_roc.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.0, label="Chance (0.500)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate (Clean Epochs)")
    ax_roc.set_ylabel("True Positive Rate (Attacked Epochs)")
    ax_roc.set_title("(a) Fault-Detection ROC (Pooled Tier 2, 20 Seeds)")
    ax_roc.legend(loc="lower right", fontsize=7.3)

    # Panel (b): Reliability / Calibration diagram (empirical vs nominal probability).
    cal_data = roc_cal.get("calibration_clean", {})
    ax_cal.plot([0.48, 1.0], [0.48, 1.0], color="#0F172A", ls="--", lw=1.1, label="Ideal")
    nll_notes: list[str] = []
    for variant, color in (
        ("m2_araim", VARIANT_COLORS["m2_araim"]),
        ("m3_hybrid", VARIANT_COLORS["m3_hybrid"]),
    ):
        rec = cal_data.get(variant, {})
        nom = rec.get("nominal_probs", [])
        emp_h = rec.get("empirical_h", [])
        emp_v = rec.get("empirical_v", [])
        if nom and emp_h:
            ax_cal.plot(
                nom,
                emp_h,
                "o-",
                color=color,
                lw=1.6,
                ms=4.5,
                label=f"{VARIANT_LABELS[variant]} H (ECE={float(rec.get('ece_h', 0.0)):.3f})",
            )
        if nom and emp_v:
            ax_cal.plot(
                nom,
                emp_v,
                "s:",
                color=color,
                lw=1.3,
                ms=3.8,
                alpha=0.85,
                label=f"{VARIANT_LABELS[variant]} V (ECE={float(rec.get('ece_v', 0.0)):.3f})",
            )
        if rec.get("nll_h_gaussian") is not None:
            nll_notes.append(
                f"{VARIANT_LABELS[variant]} traj NLL_H={float(rec['nll_h_gaussian']):.2f}, "
                f"NLL_V={float(rec['nll_v_gaussian']):.2f}"
            )

    if hybrid_config_path is not None and hybrid_config_path.exists():
        hcfg = yaml.safe_load(hybrid_config_path.read_text(encoding="utf-8"))
        val_obs = hcfg.get("training", {}).get("val", {})
        if val_obs.get("student_t_nll_model") is not None:
            nll_notes.append(
                f"Obs Student-t NLL (val): {float(val_obs['student_t_nll_model']):.2f} "
                f"vs floor {float(val_obs['student_t_nll_floor']):.2f}"
            )

    if nll_notes:
        ax_cal.text(
            0.03,
            0.97,
            "\n".join(nll_notes),
            transform=ax_cal.transAxes,
            va="top",
            ha="left",
            fontsize=6.9,
            bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#CBD5E1", "alpha": 0.94},
        )
    ax_cal.set_xlim(0.48, 1.0)
    ax_cal.set_ylim(0.0, 1.03)
    ax_cal.set_xlabel("Nominal Gaussian / Rayleigh Coverage")
    ax_cal.set_ylabel("Empirical Clean Coverage")
    ax_cal.set_title("(b) Reliability Curve & NLL (Clean Route)")
    ax_cal.legend(loc="lower right", fontsize=6.9)

    fig.suptitle(
        "M06 Detection ROC & Uncertainty Calibration · UrbanNav-HK Medium-Urban-1",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate M06 benchmark SVGs.")
    parser.add_argument("--bench-dir", type=Path, default=Path("runs/m06_bench"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--hybrid-config", type=Path, default=Path("configs/m05_hybrid.yaml"))
    parser.add_argument(
        "--gt-tum",
        type=Path,
        default=Path("data/mcap/urbannav_hk_medium/gt_enu.tum"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tier1_rows = json.loads((args.bench_dir / "summary_tier1.json").read_text(encoding="utf-8"))
    tier2_rows = json.loads(
        (args.bench_dir / "summary_tier2_20seed.json").read_text(encoding="utf-8")
    )
    roc_cal = json.loads((args.bench_dir / "roc_calibration.json").read_text(encoding="utf-8"))

    make_ablation_matrix_svg(tier1_rows, tier2_rows, args.out_dir / "m06_ablation_matrix.svg")
    make_stanford_grid_svg(
        args.bench_dir, args.gt_tum, roc_cal, args.out_dir / "m06_stanford_grid.svg"
    )
    make_failure_modes_svg(args.bench_dir, args.gt_tum, args.out_dir / "m06_failure_modes.svg")
    make_roc_calibration_svg(
        roc_cal,
        args.hybrid_config if args.hybrid_config.exists() else None,
        args.out_dir / "m06_roc_calibration.svg",
    )
    print(f"Generated 4 M06 SVGs in {args.out_dir}")


if __name__ == "__main__":
    main()
