from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from fgo_integrity.benchmark import (
    EpochSeries,
    aggregate_seed_metrics,
    bounding_rate_with_cis,
    check_run_invariants,
    classify_stanford,
    clopper_pearson_ci,
    compute_ate_metrics,
    compute_detection_metrics,
    compute_roc_auc,
    compute_rpe_metrics,
    compute_trajectory_calibration,
    effective_sample_size_ips,
    evaluate_single_run,
    load_run_series,
    sha256_file,
    write_i8_manifest,
    write_summary_tables,
)


def _make_series(
    *,
    variant: str = "m3_hybrid",
    n: int = 40,
    err_scale: float = 1.0,
    hpl_val: float = 10.0,
    pl_e_val: float = 7.0,
    pl_n_val: float = 7.0,
    hpl_floor_val: float = 5.0,
    hpl_unscaled_val: float = 8.0,
) -> EpochSeries:
    t = np.arange(n, dtype=np.float64) + 100.0
    t_rel = t - t[0]
    gt_pos = np.column_stack([t_rel * 2.0, np.zeros(n), np.zeros(n)])
    err_enu = np.column_stack(
        [
            np.full(n, 0.6 * err_scale),
            np.full(n, 0.8 * err_scale),
            np.full(n, 0.5 * err_scale),
        ]
    )
    est_pos = gt_pos + err_enu
    err_h = np.hypot(err_enu[:, 0], err_enu[:, 1])
    err_v = np.abs(err_enu[:, 2])
    err_3d = np.linalg.norm(err_enu, axis=1)
    hpl = np.full(n, hpl_val, dtype=np.float64)
    vpl = np.full(n, hpl_val * 1.2, dtype=np.float64)
    return EpochSeries(
        variant=variant,
        t=t,
        t_rel=t_rel,
        est_pos=est_pos,
        gt_pos=gt_pos,
        err_enu=err_enu,
        err_h=err_h,
        err_v=err_v,
        err_3d=err_3d,
        hpl=hpl,
        vpl=vpl,
        hpl_unscaled=np.full(n, hpl_unscaled_val, dtype=np.float64),
        vpl_unscaled=np.full(n, hpl_val, dtype=np.float64),
        hpl_floor=np.full(n, hpl_floor_val, dtype=np.float64),
        vpl_floor=np.full(n, 6.0, dtype=np.float64),
        pl_e=np.full(n, pl_e_val, dtype=np.float64),
        pl_n=np.full(n, pl_n_val, dtype=np.float64),
        pl_u=vpl,
        chi2_stat=np.linspace(1.0, 20.0, n),
        max_ss_ratio=np.where((t_rel >= 15.0) & (t_rel <= 25.0), 1.5, 0.4),
        mean_sigma_pr=np.full(n, 3.0, dtype=np.float64),
        max_p_fault=np.full(n, 1e-3, dtype=np.float64),
        alert=hpl > 15.0,
        available=hpl <= 15.0,
        bias_frozen=(t_rel >= 15.0) & (t_rel <= 25.0),
        num_excluded_fde=np.where((t_rel >= 16.0) & (t_rel <= 25.0), 1, 0).astype(np.int64),
        num_pr=np.full(n, 8, dtype=np.int64),
        num_doppler=np.full(n, 8, dtype=np.int64),
        clock_reset=np.zeros(n, dtype=np.bool_),
    )


def test_clopper_pearson_known_bounds() -> None:
    lo0, hi0 = clopper_pearson_ci(0, 100, alpha=0.05)
    assert lo0 == 0.0
    assert math.isclose(hi0, 1.0 - 0.025 ** (1.0 / 100.0), rel_tol=1e-6)

    lo1, hi1 = clopper_pearson_ci(100, 100, alpha=0.05)
    assert hi1 == 1.0
    assert math.isclose(lo1, 0.025 ** (1.0 / 100.0), rel_tol=1e-6)

    lo95, hi95 = clopper_pearson_ci(95, 100, alpha=0.05)
    assert 0.88 < lo95 < 0.90
    assert 0.98 < hi95 < 0.99

    lo_nan, hi_nan = clopper_pearson_ci(0, 0)
    assert math.isnan(lo_nan)
    assert math.isnan(hi_nan)


def test_effective_sample_size_ips_iid_vs_ar1() -> None:
    rng = np.random.default_rng(42)
    iid = rng.normal(size=1000)
    n_eff_iid, tau_iid = effective_sample_size_ips(iid)
    assert 0.7 <= tau_iid <= 2.0
    assert 500.0 <= n_eff_iid <= 1000.0

    # AR(1) with phi=0.8 has theoretical tau_int = (1+0.8)/(1-0.8) = 9.0
    phi = 0.8
    ar1 = np.zeros(2000, dtype=np.float64)
    eps = rng.normal(size=2000)
    for i in range(1, ar1.size):
        ar1[i] = phi * ar1[i - 1] + eps[i]
    n_eff_ar, tau_ar = effective_sample_size_ips(ar1)
    assert 5.0 <= tau_ar <= 15.0
    assert n_eff_ar < 450.0

    # Constant sequence handled safely.
    n_eff_c, tau_c = effective_sample_size_ips(np.ones(50))
    assert n_eff_c == 50.0
    assert tau_c == 1.0


def test_stanford_exhaustive_partition() -> None:
    # Construct one epoch in each of the 5 mutually exclusive zones with AL = 10.0.
    err = np.array([2.0, 5.0, 12.0, 8.0, 12.0], dtype=np.float64)
    pl = np.array([5.0, 4.0, 6.0, 12.0, 12.0], dtype=np.float64)
    st = classify_stanford(err, pl, al_m=10.0)
    assert st.n_total == 5
    assert st.no == 1
    assert st.mi == 1
    assert st.hmi == 1
    assert st.su_safe == 1
    assert st.su_above_al == 1
    assert st.no + st.mi + st.hmi + st.su_safe + st.su_above_al == st.n_total
    assert math.isclose(st.coverage_rate, 0.6, abs_tol=1e-12)
    assert math.isclose(st.availability_rate, 0.6, abs_tol=1e-12)


def test_roc_auc_exact_cases() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    labels = np.array([False, False, True, True])
    res_perf = compute_roc_auc(scores, labels)
    assert math.isclose(float(res_perf["auc"]), 1.0, abs_tol=1e-12)

    res_inv = compute_roc_auc(-scores, labels)
    assert math.isclose(float(res_inv["auc"]), 0.0, abs_tol=1e-12)

    res_tie = compute_roc_auc(np.ones(6), np.array([0, 0, 0, 1, 1, 1]))
    assert math.isclose(float(res_tie["auc"]), 0.5, abs_tol=1e-12)

    res_single = compute_roc_auc(scores, np.ones(4, dtype=bool))
    assert res_single["auc"] is None


def test_ate_and_rpe_analytical_drift() -> None:
    n = 30
    t = np.arange(n, dtype=np.float64)
    gt_pos = np.column_stack([t * 5.0, np.zeros(n), np.zeros(n)])
    # Constant linear drift of +0.2 m/s East -> RPE(1s)=0.2 m, RPE(10s)=2.0 m
    est_pos = gt_pos + np.column_stack([0.2 * t, np.zeros(n), np.zeros(n)])
    err_enu = est_pos - gt_pos

    ate = compute_ate_metrics(err_enu)
    assert math.isclose(ate["ate_h_max_m"], 0.2 * 29.0, abs_tol=1e-9)

    rpe1 = compute_rpe_metrics(t, est_pos, gt_pos, delta_s=1.0)
    rpe10 = compute_rpe_metrics(t, est_pos, gt_pos, delta_s=10.0)
    assert rpe1["n_pairs"] == 29.0
    assert math.isclose(rpe1["rpe_h_rmse_m"], 0.2, abs_tol=1e-9)
    assert rpe10["n_pairs"] == 20.0
    assert math.isclose(rpe10["rpe_h_rmse_m"], 2.0, abs_tol=1e-9)


def test_check_run_invariants_and_calibration() -> None:
    ok_hpl = math.hypot(7.0, 7.0)
    s_ok = _make_series(hpl_val=ok_hpl, pl_e_val=7.0, pl_n_val=7.0, hpl_floor_val=5.0)
    res_ok = check_run_invariants(s_ok, check_floor=True)
    assert res_ok["passed"] is True
    assert res_ok["i3_violations"] == 0
    assert res_ok["i4_violations"] == 0
    assert res_ok["i5_violations"] == 0

    # Violate I3 (hpl < floor), I4 (hpl < hypot(pl_e, pl_n)), I5 (hpl < unscaled)
    s_bad = _make_series(
        hpl_val=4.0, pl_e_val=5.0, pl_n_val=5.0, hpl_floor_val=6.0, hpl_unscaled_val=5.0
    )
    res_bad = check_run_invariants(s_bad, check_floor=True)
    assert res_bad["passed"] is False
    assert res_bad["i3_violations"] == 40
    assert res_bad["i4_violations"] == 80  # both ge_max and radial fail
    assert res_bad["i5_violations"] == 40

    cal = compute_trajectory_calibration(
        s_ok.err_enu, s_ok.hpl, s_ok.vpl, s_ok.pl_e, s_ok.pl_n, s_ok.pl_u
    )
    assert cal["n_epochs"] == 40
    assert 0.0 <= float(cal["ece_h"]) <= 1.0
    assert math.isfinite(float(cal["nll_h_gaussian"]))

    bci = bounding_rate_with_cis(s_ok.err_h, s_ok.hpl)
    assert bci["rate"] == 1.0
    assert bci["ci_neff_lo"] <= bci["ci_neff_hi"] == 1.0

    det = compute_detection_metrics(
        s_ok.t_rel, s_ok.max_ss_ratio, s_ok.num_excluded_fde, s_ok.alert, 15.0, 25.0
    )
    assert det["detected"] is True
    assert math.isclose(float(det["detection_delay_s"]), 0.0, abs_tol=1e-9)
    assert math.isclose(float(det["pre_attack_far"]), 0.0, abs_tol=1e-9)


def test_load_evaluate_aggregate_and_writers(tmp_path: Path) -> None:
    gt_tum = tmp_path / "gt.tum"
    gt_lines = ["# t x y z qx qy qz qw\n"]
    jsonl_path = tmp_path / "run.jsonl"
    jsonl_lines: list[str] = []
    for i in range(15):
        t = 1000.0 + float(i)
        gt_lines.append(f"{t:.6f} {i:.6f} 0.0 0.0 0.0 0.0 0.0 1.0\n")
        hpl = math.hypot(6.0, 8.0)
        jsonl_lines.append(
            json.dumps(
                {
                    "t": t,
                    "epoch": i,
                    "variant": "m3_hybrid",
                    "pos_enu": [float(i) + 1.0, 0.5, -0.2],
                    "hpl_m": hpl,
                    "vpl_m": 12.0,
                    "hpl_unscaled_m": 7.5,
                    "vpl_unscaled_m": 8.0,
                    "hpl_floor_m": 4.0,
                    "vpl_floor_m": 5.0,
                    "pl_e_m": 6.0,
                    "pl_n_m": 8.0,
                    "pl_u_m": 12.0,
                    "chi2_stat": 2.0,
                    "max_ss_ratio": 0.3,
                    "mean_sigma_pr_m": 3.5,
                    "max_p_fault": 1e-3,
                    "alert": False,
                    "available": True,
                    "bias_frozen": False,
                    "num_excluded_fde": 0,
                    "num_pr": 9,
                    "num_doppler": 9,
                    "clock_reset": False,
                }
            )
            + "\n"
        )
    gt_tum.write_text("".join(gt_lines), encoding="utf-8")
    jsonl_path.write_text("".join(jsonl_lines), encoding="utf-8")

    series = load_run_series(jsonl_path, gt_tum)
    row_m3 = evaluate_single_run(
        series, scenario="zero_attack", tier="tier1", seed=42, val_window=(2.0, 10.0)
    )
    assert row_m3["invariants_passed"] is True
    assert math.isclose(float(row_m3["cov_h_full"]), 1.0, abs_tol=1e-12)

    m0_series = _make_series(variant="m0_l2", n=15, hpl_val=0.0)
    row_m0 = evaluate_single_run(m0_series, scenario="zero_attack", tier="tier1", seed=42)
    assert row_m0["cov_h_full"] is None
    assert row_m0["nll_h_gaussian"] is None

    agg = aggregate_seed_metrics(
        [
            {"scenario": "s", "variant": "m3_hybrid", "ate_h_rmse_m": 5.0},
            {"scenario": "s", "variant": "m3_hybrid", "ate_h_rmse_m": 7.0},
        ],
        ["scenario", "variant"],
        ["ate_h_rmse_m"],
    )
    assert len(agg) == 1
    assert agg[0]["n_seeds"] == 2
    assert math.isclose(float(agg[0]["ate_h_rmse_m_mean"]), 6.0, abs_tol=1e-12)
    assert float(agg[0]["ate_h_rmse_m_ci95_lo"]) < 6.0 < float(agg[0]["ate_h_rmse_m_ci95_hi"])

    out_dir = tmp_path / "tables"
    write_info = write_summary_tables([row_m3, row_m0], out_dir, "summary")
    assert Path(str(write_info["csv"])).exists()
    assert Path(str(write_info["json"])).exists()

    manifest = write_i8_manifest(out_dir, {"seed": 42}, [gt_tum, jsonl_path])
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["invariant"] == "I8"
    assert payload["files_sha256"][str(gt_tum)] == sha256_file(gt_tum)
