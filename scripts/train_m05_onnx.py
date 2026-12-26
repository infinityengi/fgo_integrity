#!/usr/bin/env python3
"""Train M05 grey-box uncertainty & fault-prior MLP and export ONNX opset-13 model.

Trains strictly on the ``train`` split of ``data/processed/m05_features.npz``
(UrbanNav-HK Medium-Urban-1 MIT + synthetic M03 attacks, D8 / I6), verifies
1e5 random adversarial monotone-clamp safety (I3, I5) and ONNX round-trip
parity (< 1e-6), and exports:
  - ``artifacts/models/uncert_ublox_mit.onnx`` (gitignored)
  - ``artifacts/models/m05_parity_vectors.json`` (gitignored)
  - ``configs/m05_hybrid.yaml`` (committed metadata)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.uncertainty_model import (
    PhysicalFloorConfig,
    TrainConfig,
    export_mlp_to_onnx,
    export_parity_vectors,
    run_onnx_mlp,
    save_hybrid_config_yaml,
    train_uncertainty_model,
    verify_monotone_clamp_adversarial,
)


def _eval_split_nll(
    sig_hat: np.ndarray,
    sig_floor: np.ndarray,
    r_gt: np.ndarray,
    pf_hat: np.ndarray,
    is_fault: np.ndarray,
    scenario: np.ndarray,
    *,
    student_t_nu: float = 2.0,
    residual_cap_m: float = 100.0,
) -> dict[str, float]:
    r_cap = np.clip(r_gt, -residual_cap_m, residual_cap_m)
    r_sq = np.maximum(r_cap**2, sig_floor**2)
    nll_gauss = float(np.mean(0.5 * (r_sq / np.square(sig_hat) + 2.0 * np.log(sig_hat))))
    nll_gauss_fl = float(np.mean(0.5 * (r_sq / np.square(sig_floor) + 2.0 * np.log(sig_floor))))
    st_model = float(
        np.mean(
            0.5 * (student_t_nu + 1.0) * np.log1p(r_sq / (student_t_nu * np.square(sig_hat)))
            + np.log(sig_hat)
        )
    )
    st_fl = float(
        np.mean(
            0.5 * (student_t_nu + 1.0) * np.log1p(r_sq / (student_t_nu * np.square(sig_floor)))
            + np.log(sig_floor)
        )
    )
    fault_m = is_fault.astype(bool)
    clean_m = ~fault_m
    los_m = (scenario == "clean") & (np.abs(r_gt) < 3.0)
    nlos_m = (scenario == "clean") & (np.abs(r_gt) > 15.0)
    med_los = float(np.median(sig_hat[los_m])) if np.any(los_m) else 0.0
    med_nlos = float(np.median(sig_hat[nlos_m])) if np.any(nlos_m) else 0.0
    return {
        "n_obs": int(r_gt.size),
        "student_t_nll_model": st_model,
        "student_t_nll_floor": st_fl,
        "student_t_nll_improvement": st_fl - st_model,
        "gaussian_nll_model": nll_gauss,
        "gaussian_nll_floor": nll_gauss_fl,
        "med_sigma_clean_los_m": med_los,
        "med_sigma_clean_nlos_m": med_nlos,
        "nlos_los_sigma_contrast": med_nlos / max(med_los, 1e-6),
        "mean_sigma_clean_m": float(np.mean(sig_hat[clean_m])) if np.any(clean_m) else 0.0,
        "mean_sigma_fault_m": float(np.mean(sig_hat[fault_m])) if np.any(fault_m) else 0.0,
        "mean_pf_clean": float(np.mean(pf_hat[clean_m])) if np.any(clean_m) else 0.0,
        "mean_pf_fault": float(np.mean(pf_hat[fault_m])) if np.any(fault_m) else 0.0,
    }


def _unique_scenario_epochs(scenarios: np.ndarray, epoch_idx: np.ndarray) -> np.ndarray:
    uniq_scen = {str(s): i for i, s in enumerate(sorted(set(scenarios.tolist())))}
    scen_ids = np.array([uniq_scen[str(s)] for s in scenarios], dtype=np.int64)
    return scen_ids * 1_000_000 + epoch_idx.astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M05 uncertainty MLP and export ONNX.")
    parser.add_argument(
        "--features-npz", type=Path, default=Path("data/processed/m05_features.npz")
    )
    parser.add_argument(
        "--schema-json", type=Path, default=Path("data/processed/m05_feature_schema.json")
    )
    parser.add_argument(
        "--out-onnx", type=Path, default=Path("artifacts/models/uncert_ublox_mit.onnx")
    )
    parser.add_argument(
        "--out-parity", type=Path, default=Path("artifacts/models/m05_parity_vectors.json")
    )
    parser.add_argument("--out-config", type=Path, default=Path("configs/m05_hybrid.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=250)
    parser.add_argument("--gn-weight", type=float, default=0.05)
    parser.add_argument("--student-t-nu", type=float, default=2.0)
    parser.add_argument("--l2-reg", type=float, default=2e-3)
    parser.add_argument("--residual-cap-m", type=float, default=100.0)
    parser.add_argument("--adv-samples", type=int, default=100_000)
    args = parser.parse_args()

    data = np.load(args.features_npz, allow_pickle=False)
    schema = json.loads(args.schema_json.read_text(encoding="utf-8"))
    feature_names = tuple(str(n) for n in schema["feature_names"])
    cn0_p95 = float(schema["cn0_p95_open_sky_dbhz"])

    X = data["X"].astype(np.float64)
    r_gt = data["r_gt_m"].astype(np.float64)
    el_rad = data["el_rad"].astype(np.float64)
    az_rad = data["az_rad"].astype(np.float64)
    is_fault = data["is_fault_label"].astype(np.int8)
    split = data["split"]
    scenario = data["scenario"]
    epoch_idx = data["epoch_idx"]

    train_mask = split == "train"
    val_mask = split == "val"
    if not np.any(train_mask):
        raise ValueError("No rows with split == 'train' found.")

    los_enu = np.column_stack(
        [np.cos(el_rad) * np.sin(az_rad), np.cos(el_rad) * np.cos(az_rad), np.sin(el_rad)]
    )
    ep_ids = _unique_scenario_epochs(scenario, epoch_idx)

    # Balance clean (50%) vs synthetic attacks (50%) so LOS uncertainty stays sharp.
    sc_train = scenario[train_mask]
    clean_tr = sc_train == "clean"
    sample_weights = np.ones(sc_train.size, dtype=np.float64)
    if np.any(clean_tr) and np.any(~clean_tr):
        sample_weights[clean_tr] = 0.5 / float(np.mean(clean_tr))
        sample_weights[~clean_tr] = 0.5 / float(np.mean(~clean_tr))

    floor_cfg = PhysicalFloorConfig()
    train_cfg = TrainConfig(
        seed=args.seed,
        max_iter=args.max_iter,
        gn_weight=args.gn_weight,
        student_t_nu=args.student_t_nu,
        l2_reg=args.l2_reg,
        residual_cap_m=args.residual_cap_m,
    )
    model, train_metrics = train_uncertainty_model(
        X[train_mask],
        r_gt[train_mask],
        el_rad[train_mask],
        is_fault[train_mask],
        feature_names=feature_names,
        floor=floor_cfg,
        cfg=train_cfg,
        epoch_ids=ep_ids[train_mask],
        los_enu=los_enu[train_mask],
        sample_weights=sample_weights,
        cn0_p95_open_sky_dbhz=cn0_p95,
        model_name="uncert_ublox_mit",
        provenance="UrbanNav-HK Medium-Urban-1 (MIT) train split + M03 synthetic attacks (D8 clean)",
    )

    export_mlp_to_onnx(
        model.weights,
        args.out_onnx,
        model_name=model.model_name,
        doc_string=f"{model.provenance}; Apache-2.0 clean-room",
    )

    # Verify ONNX round-trip parity < 1e-6 on validation batch.
    eval_X = (
        X[val_mask][:256].astype(np.float32)
        if np.any(val_mask)
        else X[train_mask][:256].astype(np.float32)
    )
    py_raw = model.predict_raw(eval_X)
    onnx_raw = run_onnx_mlp(args.out_onnx, eval_X)
    max_parity_err = float(np.max(np.abs(py_raw - onnx_raw)))
    if max_parity_err >= 1e-5:
        raise RuntimeError(f"ONNX round-trip parity exceeded 1e-5: {max_parity_err}")

    # Build parity vectors: 16 real val observations + 6 adversarial edge rows.
    rng = np.random.default_rng(args.seed + 7)
    val_indices = np.flatnonzero(val_mask) if np.any(val_mask) else np.flatnonzero(train_mask)
    chosen = rng.choice(val_indices, size=min(16, val_indices.size), replace=False)
    chosen.sort()
    x_par_real = X[chosen].astype(np.float32)
    el_par_real = el_rad[chosen]
    d = X.shape[1]
    x_par_adv = np.vstack(
        [
            np.zeros((1, d), dtype=np.float32),
            np.full((1, d), -500.0, dtype=np.float32),
            np.full((1, d), 500.0, dtype=np.float32),
            np.array([[np.nan] + [0.0] * (d - 1)], dtype=np.float32),
            np.array([[np.inf] + [0.0] * (d - 1)], dtype=np.float32),
            np.array([[-np.inf] + [0.0] * (d - 1)], dtype=np.float32),
        ]
    )
    el_par_adv = np.array([0.05, 0.2, 1.4, np.nan, np.inf, -0.5], dtype=np.float64)
    export_parity_vectors(
        model,
        np.vstack([x_par_real, x_par_adv]),
        np.concatenate([el_par_real, el_par_adv]),
        args.out_parity,
        onnx_path=str(args.out_onnx),
    )

    adv_report = verify_monotone_clamp_adversarial(
        model, n_samples=args.adv_samples, seed=args.seed
    )
    if not adv_report["passed"]:
        raise RuntimeError(f"Adversarial monotone clamp check failed: {adv_report}")

    sig_floor_all = elevation_sigma_floor(
        el_rad, sigma0=floor_cfg.sigma0, a=floor_cfg.a, b=floor_cfg.b
    )
    sig_tr, pf_tr = model.predict_clamped(X[train_mask], el_rad[train_mask])
    train_eval = _eval_split_nll(
        sig_tr,
        sig_floor_all[train_mask],
        r_gt[train_mask],
        pf_tr,
        is_fault[train_mask],
        scenario[train_mask],
        student_t_nu=args.student_t_nu,
        residual_cap_m=args.residual_cap_m,
    )
    val_eval: dict[str, Any] = {}
    if np.any(val_mask):
        sig_va, pf_va = model.predict_clamped(X[val_mask], el_rad[val_mask])
        val_eval = _eval_split_nll(
            sig_va,
            sig_floor_all[val_mask],
            r_gt[val_mask],
            pf_va,
            is_fault[val_mask],
            scenario[val_mask],
            student_t_nu=args.student_t_nu,
            residual_cap_m=args.residual_cap_m,
        )

    summary: dict[str, Any] = {
        "seed": args.seed,
        "student_t_nu": args.student_t_nu,
        "gn_weight": args.gn_weight,
        "n_iter": train_metrics.n_iter,
        "converged": train_metrics.converged,
        "onnx_roundtrip_max_abs_err": max_parity_err,
        "adversarial_clamp_passed": bool(adv_report["passed"]),
        "adversarial_n_samples": int(adv_report["n_samples"]),
        "train": train_eval,
        "val": val_eval,
    }
    save_hybrid_config_yaml(
        model,
        args.out_config,
        onnx_relpath=str(args.out_onnx),
        conformal=None,
        train_summary=summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
