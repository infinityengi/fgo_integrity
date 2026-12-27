#!/usr/bin/env python3
"""Run offline GT-replay Online ACI drift diagnostic on held-out UrbanNav routes.

Strictly an **offline ground-truth replay diagnostic** (SPEC.md §5, D5,
Gibbs & Candès 2021). Deployed `M3_hybrid` always uses frozen split-conformal
scales (`s_h=1.325901, s_v=1.774577 >= 1.0`, Invariant I5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fgo_integrity.aci import ACIConfig, ACIResult, run_online_aci
from fgo_integrity.benchmark import EpochSeries, load_run_series

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"
OUT_JSON = ROOT / "runs" / "m09_extra" / "aci_diagnostic_summary.json"
OUT_SVG = ROOT / "docs" / "assets" / "m09_aci_drift_diagnostic.svg"

# Frozen offline split-conformal scales calibrated strictly on TST cal [10, 130] s (D12).
FROZEN_SCALE_H = 1.3259012683804572
FROZEN_SCALE_V = 1.7745772875790287
ALPHA_TARGET = 0.05
ACI_GAMMA = 0.05
ACI_WINDOW = 120
ACI_MAX_SCALE = 10.0

# Okabe-Ito colorblind-safe palette
C_ERR = "#334155"
C_FROZEN = "#D55E00"
C_ACI = "#009E73"
C_ACI_V = "#0072B2"
C_REF = "#56B4E9"
C_WARN = "#E69F00"

ROUTES: tuple[tuple[str, str, Path, Path], ...] = (
    (
        "mongkok",
        "Held-Out Mong Kok (Harsh-Urban-1, I6)",
        ROOT / "runs" / "m08_verified" / "mongkok" / "runs" / "zero_attack__m3_hybrid.jsonl",
        ROOT / "data" / "mcap" / "urbannav_hk_harsh_mongkok" / "gt_enu.tum",
    ),
    (
        "whampoa",
        "Held-Out Whampoa (Deep-Urban-1, I6)",
        ROOT / "runs" / "m09_extra" / "whampoa" / "runs" / "zero_attack__m3_hybrid.jsonl",
        ROOT / "data" / "mcap" / "urbannav_hk_deep_whampoa" / "gt_enu.tum",
    ),
)


def _rolling_coverage(covered: np.ndarray, window: int = 120) -> np.ndarray:
    c = covered.astype(np.float64)
    out = np.full(c.size, np.nan, dtype=np.float64)
    for i in range(c.size):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(c[lo : i + 1]))
    return out


def _evaluate_route(
    key: str,
    label: str,
    jsonl_path: Path,
    gt_path: Path,
) -> tuple[EpochSeries, ACIResult, ACIResult, dict[str, Any]]:
    series = load_run_series(jsonl_path, gt_path)
    cfg_h = ACIConfig(
        alpha=ALPHA_TARGET,
        gamma=ACI_GAMMA,
        window_size=ACI_WINDOW,
        init_scale=FROZEN_SCALE_H,
        min_scale=1.0,
        max_scale=ACI_MAX_SCALE,
    )
    cfg_v = ACIConfig(
        alpha=ALPHA_TARGET,
        gamma=ACI_GAMMA,
        window_size=ACI_WINDOW,
        init_scale=FROZEN_SCALE_V,
        min_scale=1.0,
        max_scale=ACI_MAX_SCALE,
    )
    aci_h = run_online_aci(series.err_h, series.hpl_unscaled, config=cfg_h)
    aci_v = run_online_aci(series.err_v, series.vpl_unscaled, config=cfg_v)

    frozen_h_cov = float(np.mean(series.err_h <= series.hpl))
    frozen_v_cov = float(np.mean(series.err_v <= series.vpl))
    frozen_h_med_pl = float(np.median(series.hpl))
    frozen_v_med_pl = float(np.median(series.vpl))
    aci_h_med_pl = float(np.median(aci_h.pl_aci[aci_h.valid]))
    aci_v_med_pl = float(np.median(aci_v.pl_aci[aci_v.valid]))

    # Hard Invariant I5 verification across all emitted epochs.
    i5_h_viol = int(np.sum(aci_h.scale_t < 1.0 - 1e-12))
    i5_v_viol = int(np.sum(aci_v.scale_t < 1.0 - 1e-12))

    # Determinism check (I8) on exact same arrays.
    aci_h_chk = run_online_aci(series.err_h, series.hpl_unscaled, config=cfg_h)
    i8_ok = bool(np.array_equal(aci_h.scale_t, aci_h_chk.scale_t))

    summary: dict[str, Any] = {
        "route": key,
        "label": label,
        "jsonl_path": str(jsonl_path.relative_to(ROOT)),
        "gt_path": str(gt_path.relative_to(ROOT)),
        "n_epochs": int(series.t.size),
        "duration_s": float(series.t_rel[-1] - series.t_rel[0]),
        "i5_violations": i5_h_viol + i5_v_viol,
        "i8_deterministic": i8_ok,
        "horizontal": {
            "frozen_scale": FROZEN_SCALE_H,
            "frozen_coverage": frozen_h_cov,
            "frozen_med_hpl_m": frozen_h_med_pl,
            "aci": aci_h.to_summary_dict(),
            "aci_med_hpl_m": aci_h_med_pl,
        },
        "vertical": {
            "frozen_scale": FROZEN_SCALE_V,
            "frozen_coverage": frozen_v_cov,
            "frozen_med_vpl_m": frozen_v_med_pl,
            "aci": aci_v.to_summary_dict(),
            "aci_med_vpl_m": aci_v_med_pl,
        },
    }
    return series, aci_h, aci_v, summary


def _plot_diagnostic(
    results: list[tuple[EpochSeries, ACIResult, ACIResult, dict[str, Any]]],
) -> None:
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), sharex="col")
    fig.suptitle(
        "Offline GT-Replay ACI Drift Diagnostic — Never Deployed Online\n"
        f"(Gibbs & Candès 2021; α={ALPHA_TARGET:.2f}, γ={ACI_GAMMA:.2f}, "
        f"window={ACI_WINDOW} s, hard clamp s_t ≥ 1.0 per I5)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )

    for col, (series, aci_h, aci_v, info) in enumerate(results):
        t = series.t_rel
        ax_cov = axes[0, col]
        ax_sc = axes[1, col]

        f_cov_h = 100.0 * _rolling_coverage(series.err_h <= series.hpl, window=ACI_WINDOW)
        a_cov_h = 100.0 * _rolling_coverage(aci_h.err_ind == 0.0, window=ACI_WINDOW)
        f_cov_v = 100.0 * _rolling_coverage(series.err_v <= series.vpl, window=ACI_WINDOW)
        a_cov_v = 100.0 * _rolling_coverage(aci_v.err_ind == 0.0, window=ACI_WINDOW)

        f_h_pct = 100.0 * float(info["horizontal"]["frozen_coverage"])
        a_h_pct = 100.0 * float(info["horizontal"]["aci"]["coverage_rate"])
        f_v_pct = 100.0 * float(info["vertical"]["frozen_coverage"])
        a_v_pct = 100.0 * float(info["vertical"]["aci"]["coverage_rate"])

        ax_cov.axhline(95.0, color="#334155", ls=":", lw=1.1, label="Nominal 95% target")
        ax_cov.plot(t, f_cov_h, color=C_FROZEN, lw=1.4, ls="--", label=f"Frozen H ({f_h_pct:.1f}%)")
        ax_cov.plot(t, a_cov_h, color=C_ACI, lw=1.8, label=f"Offline ACI H ({a_h_pct:.1f}%)")
        ax_cov.plot(
            t,
            f_cov_v,
            color=C_WARN,
            lw=1.1,
            ls=":",
            alpha=0.85,
            label=f"Frozen V ({f_v_pct:.1f}%)",
        )
        ax_cov.plot(
            t,
            a_cov_v,
            color=C_ACI_V,
            lw=1.3,
            alpha=0.85,
            label=f"Offline ACI V ({a_v_pct:.1f}%)",
        )
        ax_cov.set_ylim(18.0, 104.0)
        ax_cov.set_title(
            f"({chr(ord('a') + col)}) {info['label']} (n={info['n_epochs']})\n"
            f"Rolling {ACI_WINDOW} s Coverage: Frozen vs Offline ACI",
            fontsize=9.8,
        )
        if col == 0:
            ax_cov.set_ylabel("Empirical Coverage (%)")
        ax_cov.legend(loc="lower left", fontsize=7.3, ncol=2, frameon=True)
        ax_cov.grid(alpha=0.35)

        h_med = float(info["horizontal"]["aci"]["median_scale"])
        v_med = float(info["vertical"]["aci"]["median_scale"])
        ax_sc.axhline(1.0, color="#334155", ls="-", lw=1.0, label="I5 floor (s = 1.0)")
        ax_sc.axhline(
            FROZEN_SCALE_H,
            color=C_FROZEN,
            ls="--",
            lw=1.3,
            label=f"Frozen s_H = {FROZEN_SCALE_H:.2f}",
        )
        ax_sc.axhline(
            FROZEN_SCALE_V,
            color=C_WARN,
            ls=":",
            lw=1.3,
            label=f"Frozen s_V = {FROZEN_SCALE_V:.2f}",
        )
        ax_sc.plot(t, aci_h.scale_t, color=C_ACI, lw=1.5, label=f"ACI s_t,H (med {h_med:.2f})")
        ax_sc.plot(
            t,
            aci_v.scale_t,
            color=C_ACI_V,
            lw=1.2,
            alpha=0.85,
            label=f"ACI s_t,V (med {v_med:.2f})",
        )
        ax_sc.set_ylim(0.5, 10.6)
        ax_sc.set_xlabel("Relative Time t_rel (s)")
        if col == 0:
            ax_sc.set_ylabel("Conformal Scale s_t (≥ 1.0)")
        ax_sc.set_title(
            f"({chr(ord('c') + col)}) Adaptive Scale Drift Diagnostic\n"
            f"Offline Replay Only — I5 Violations: {info['i5_violations']}",
            fontsize=9.6,
        )
        ax_sc.legend(loc="upper right", fontsize=7.2, ncol=2, frameon=True)
        ax_sc.grid(alpha=0.35)

    fig.text(
        0.5,
        0.005,
        "Diagnostic only (requires ground-truth errors at each epoch). "
        "Deployed M3_hybrid protection levels remain strictly frozen at s_H=1.326, s_V=1.775.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.94), h_pad=1.6, w_pad=1.8)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SVG, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    results = [_evaluate_route(key, label, jp, gt) for key, label, jp, gt in ROUTES]
    summaries = [info for _, _, _, info in results]

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": "offline_gt_replay_diagnostic_never_deployed_online",
        "method": "Gibbs & Candes (2021) Online ACI with hard I5 clamp s_t >= 1.0",
        "config": {
            "alpha_target": ALPHA_TARGET,
            "gamma": ACI_GAMMA,
            "window_size": ACI_WINDOW,
            "frozen_scale_h": FROZEN_SCALE_H,
            "frozen_scale_v": FROZEN_SCALE_V,
            "min_scale": 1.0,
            "max_scale": ACI_MAX_SCALE,
        },
        "routes": {s["route"]: s for s in summaries},
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plot_diagnostic(results)

    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_SVG}")
    for s in summaries:
        hz = s["horizontal"]
        vt = s["vertical"]
        print(
            f"[{s['route']}] n={s['n_epochs']} I5_viol={s['i5_violations']} I8={s['i8_deterministic']} | "
            f"H: frozen={100 * hz['frozen_coverage']:.2f}% (s={hz['frozen_scale']:.3f}, medPL={hz['frozen_med_hpl_m']:.2f}m) -> "
            f"ACI={100 * hz['aci']['coverage_rate']:.2f}% (med_s={hz['aci']['median_scale']:.3f}, p95_s={hz['aci']['p95_scale']:.3f}, medPL={hz['aci_med_hpl_m']:.2f}m) | "
            f"V: frozen={100 * vt['frozen_coverage']:.2f}% (s={vt['frozen_scale']:.3f}, medPL={vt['frozen_med_vpl_m']:.2f}m) -> "
            f"ACI={100 * vt['aci']['coverage_rate']:.2f}% (med_s={vt['aci']['median_scale']:.3f}, p95_s={vt['aci']['p95_scale']:.3f}, medPL={vt['aci_med_vpl_m']:.2f}m)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
