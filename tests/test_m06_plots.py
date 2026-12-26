from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_bench_dir(bench_dir: Path, gt_tum: Path) -> None:
    runs_dir = bench_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    gt_lines = ["# t x y z qx qy qz qw\n"]
    for i in range(40):
        t = 1000.0 + float(i)
        gt_lines.append(f"{t:.6f} {float(i):.6f} 0.0 0.0 0.0 0.0 0.0 1.0\n")
    gt_tum.write_text("".join(gt_lines), encoding="utf-8")

    variants = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
    jobs = []
    tier1_rows = []
    for sc in ("zero_attack", "broadband_jam"):
        for v in variants:
            tier1_rows.append(
                {"scenario": sc, "variant": v, "ate_h_rmse_m": 5.0 if v == "m3_hybrid" else 10.0}
            )

    tier2_rows = []
    for sc in ("broadband_jam", "gradual_pulloff"):
        for v in variants:
            tier2_rows.append(
                {
                    "scenario": sc,
                    "variant": v,
                    "ate_h_rmse_m_mean": 6.0 if v == "m3_hybrid" else 12.0,
                    "ate_h_rmse_m_ci95_lo": 5.5 if v == "m3_hybrid" else 11.0,
                    "ate_h_rmse_m_ci95_hi": 6.5 if v == "m3_hybrid" else 13.0,
                    "cov_h_full_mean": 0.96
                    if v == "m3_hybrid"
                    else (0.10 if v == "m2_araim" else None),
                    "cov_h_full_ci95_lo": 0.94
                    if v == "m3_hybrid"
                    else (0.08 if v == "m2_araim" else None),
                    "cov_h_full_ci95_hi": 0.98
                    if v == "m3_hybrid"
                    else (0.12 if v == "m2_araim" else None),
                }
            )

    def write_run(
        tier: str, sc: str, seed: int, variant: str, t0: float | None, t1: float | None
    ) -> None:
        job_id = f"{tier}__{sc}__s{seed:02d}__{variant}"
        jsonl = runs_dir / f"{job_id}.jsonl"
        lines = []
        for i in range(40):
            hpl = 10.0 if variant == "m3_hybrid" else (3.0 if variant == "m2_araim" else 0.0)
            lines.append(
                json.dumps(
                    {
                        "t": 1000.0 + float(i),
                        "epoch": i,
                        "variant": variant,
                        "pos_enu": [float(i) + 1.5, 0.5, 0.2],
                        "hpl_m": hpl,
                        "vpl_m": hpl * 1.2,
                        "hpl_unscaled_m": hpl * 0.8,
                        "vpl_unscaled_m": hpl,
                        "hpl_floor_m": hpl * 0.5,
                        "vpl_floor_m": hpl * 0.6,
                        "pl_e_m": hpl / math.sqrt(2.0),
                        "pl_n_m": hpl / math.sqrt(2.0),
                        "pl_u_m": hpl * 1.2,
                        "chi2_stat": 10.0 if i >= 20 else 2.0,
                        "max_ss_ratio": 1.4 if i >= 20 else 0.4,
                        "mean_sigma_pr_m": 3.0,
                        "max_p_fault": 1e-3,
                        "alert": False,
                        "available": True,
                        "bias_frozen": False,
                        "num_excluded_fde": 0,
                        "num_pr": 3 if (sc == "fm_starvation_lt5" and 10 <= i <= 25) else 9,
                        "num_doppler": 8,
                        "clock_reset": False,
                    }
                )
                + "\n"
            )
        jsonl.write_text("".join(lines), encoding="utf-8")
        jobs.append(
            {
                "job_id": job_id,
                "tier": tier,
                "scenario": sc,
                "seed": seed,
                "variant": variant,
                "attack_start_s": t0,
                "attack_end_s": t1,
                "is_probe": False,
            }
        )

    for v in ("m2_araim", "m3_hybrid"):
        write_run("tier1", "zero_attack", 42, v, None, None)
        write_run("tier2", "broadband_jam", 0, v, 10.0, 25.0)
    for sc in ("fm_coordinated_slow_pulloff", "fm_persistent_gt_lag", "fm_starvation_lt5"):
        for v in ("m0_l2", "m2_araim", "m3_hybrid"):
            write_run("tier3", sc, 42, v, 10.0, 25.0)

    (bench_dir / "jobs.jsonl").write_text(
        "".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8"
    )
    (bench_dir / "summary_tier1.json").write_text(json.dumps(tier1_rows), encoding="utf-8")
    (bench_dir / "summary_tier2_20seed.json").write_text(json.dumps(tier2_rows), encoding="utf-8")

    st_stub = {
        "coverage_ci": {
            "rate": 0.96,
            "ci_raw_lo": 0.93,
            "ci_raw_hi": 0.98,
            "n_eff": 20.0,
            "ci_neff_lo": 0.75,
            "ci_neff_hi": 0.99,
        },
        "stanford_urban": {
            "n_total": 40,
            "no": 38,
            "su_safe": 1,
            "su_above_al": 0,
            "mi": 1,
            "hmi": 0,
        },
    }
    roc_cal = {
        "al_h_urban_m": 15.0,
        "al_h_tight_m": 3.0,
        "roc": {
            v: {
                "max_ss_ratio": {"auc": 0.85, "fpr": [0.0, 0.2, 1.0], "tpr": [0.0, 0.8, 1.0]},
                "chi2_stat": {"auc": 0.80, "fpr": [0.0, 0.3, 1.0], "tpr": [0.0, 0.75, 1.0]},
            }
            for v in ("m2_araim", "m3_hybrid")
        },
        "calibration_clean": {
            v: {
                "nominal_probs": [0.5, 0.8, 0.95],
                "empirical_h": [0.48, 0.78, 0.94],
                "empirical_v": [0.52, 0.81, 0.96],
                "ece_h": 0.017,
                "ece_v": 0.013,
                "nll_h_gaussian": 4.2,
                "nll_v_gaussian": 2.1,
            }
            for v in ("m2_araim", "m3_hybrid")
        },
        "stanford_pooled_clean": {"m2_araim": st_stub, "m3_hybrid": st_stub},
        "stanford_pooled_tier2_attacked": {"m2_araim": st_stub, "m3_hybrid": st_stub},
    }
    (bench_dir / "roc_calibration.json").write_text(json.dumps(roc_cal), encoding="utf-8")


def test_plot_m06_results_generates_four_valid_svgs(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    out_dir = tmp_path / "assets"
    gt_tum = tmp_path / "gt.tum"
    _write_synthetic_bench_dir(bench_dir, gt_tum)

    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "plot_m06_results.py"),
            "--bench-dir",
            str(bench_dir),
            "--out-dir",
            str(out_dir),
            "--gt-tum",
            str(gt_tum),
            "--hybrid-config",
            str(tmp_path / "nonexistent.yaml"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    expected = {
        "m06_ablation_matrix.svg": "Ablation Matrix",
        "m06_stanford_grid.svg": "Stanford Integrity Grid",
        "m06_failure_modes.svg": "Failure Modes",
        "m06_roc_calibration.svg": "ROC",
    }
    for fname, marker in expected.items():
        svg_path = out_dir / fname
        assert svg_path.exists(), f"Missing {svg_path}"
        content = svg_path.read_text(encoding="utf-8")
        assert svg_path.stat().st_size > 1000
        assert "<svg" in content
        assert marker in content
