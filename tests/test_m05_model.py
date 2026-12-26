from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fgo_integrity.uncertainty_model import (
    DEFAULT_FEATURE_NAMES,
    PhysicalFloorConfig,
    TrainConfig,
    calibrate_split_conformal,
    compute_prior_conditioned_gn_loss_and_grad,
    export_mlp_to_onnx,
    export_parity_vectors,
    load_hybrid_config_yaml,
    load_mlp_from_onnx,
    run_onnx_mlp,
    save_hybrid_config_yaml,
    serialize_mlp_to_onnx_bytes,
    train_uncertainty_model,
    verify_monotone_clamp_adversarial,
)


def _make_synthetic_gnss_dataset(
    n_epochs: int = 40, sats_per_epoch: int = 8, seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_epochs * sats_per_epoch
    el_deg = rng.uniform(10.0, 82.0, size=n)
    el_rad = np.deg2rad(el_deg)
    az_rad = rng.uniform(0.0, 2.0 * np.pi, size=n)
    sin_el = np.sin(np.clip(el_rad, np.deg2rad(5.0), np.pi / 2.0))
    is_fault = (rng.uniform(0.0, 1.0, size=n) < 0.25).astype(np.int8)

    cn0_tilde = np.where(
        is_fault == 1,
        rng.normal(-18.0, 4.0, size=n),
        rng.normal(-4.0, 3.0, size=n),
    )
    pr_innov = np.where(
        is_fault == 1,
        rng.normal(25.0, 12.0, size=n),
        rng.normal(0.0, 1.8, size=n),
    )
    dop_innov = np.where(
        is_fault == 1,
        rng.normal(2.0, 1.5, size=n),
        rng.normal(0.0, 0.2, size=n),
    )
    lock_count = np.where(
        is_fault == 1, rng.uniform(1.0, 8.0, size=n), rng.uniform(10.0, 60.0, size=n)
    )
    const_id = rng.integers(0, 2, size=n).astype(np.float64)
    n_sats = np.full(n, float(sats_per_epoch), dtype=np.float64)

    X = np.column_stack(
        [
            el_deg,
            sin_el,
            cn0_tilde,
            pr_innov,
            np.abs(pr_innov),
            dop_innov,
            np.abs(dop_innov),
            lock_count,
            const_id,
            n_sats,
        ]
    ).astype(np.float32)

    r_gt = np.where(
        is_fault == 1,
        pr_innov + rng.normal(0.0, 4.0, size=n),
        rng.normal(0.0, 1.2 / sin_el, size=n),
    )
    epoch_ids = np.repeat(np.arange(n_epochs, dtype=np.int64), sats_per_epoch)
    los_enu = np.column_stack(
        [np.cos(el_rad) * np.sin(az_rad), np.cos(el_rad) * np.cos(az_rad), np.sin(el_rad)]
    )
    return X, r_gt, el_rad, is_fault, epoch_ids, los_enu


def test_prior_conditioned_gn_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(7)
    # Mix a 6-sat epoch and an underdetermined 2-sat deep urban canyon epoch (n_sat < 4).
    epoch_ids = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
    el = np.deg2rad(rng.uniform(15.0, 75.0, size=8))
    az = rng.uniform(0.0, 2.0 * np.pi, size=8)
    los = np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    sig_floor = np.full(8, 1.2, dtype=np.float64)
    r_gt = rng.normal(0.0, 6.0, size=8)
    log_infl = rng.uniform(0.1, 2.0, size=8)

    loss, grad = compute_prior_conditioned_gn_loss_and_grad(
        log_infl, sig_floor, r_gt, los, epoch_ids
    )
    assert np.isfinite(loss)
    assert np.all(np.isfinite(grad))

    eps = 1e-6
    num_grad = np.zeros_like(grad)
    for i in range(8):
        p_plus = log_infl.copy()
        p_minus = log_infl.copy()
        p_plus[i] += eps
        p_minus[i] -= eps
        lp, _ = compute_prior_conditioned_gn_loss_and_grad(p_plus, sig_floor, r_gt, los, epoch_ids)
        lm, _ = compute_prior_conditioned_gn_loss_and_grad(p_minus, sig_floor, r_gt, los, epoch_ids)
        num_grad[i] = (lp - lm) / (2.0 * eps)

    assert np.max(np.abs(grad - num_grad)) < 1e-6


@pytest.mark.parametrize("activation", ["Relu", "Tanh"])
def test_onnx_export_roundtrip_parity_lt_1e5(tmp_path: Path, activation: str) -> None:
    X, r_gt, el_rad, is_fault, epoch_ids, los_enu = _make_synthetic_gnss_dataset(n_epochs=25)
    cfg = TrainConfig(hidden_dims=(16, 8), activation=activation, max_iter=60, seed=11)
    model, _ = train_uncertainty_model(
        X, r_gt, el_rad, is_fault, cfg=cfg, epoch_ids=epoch_ids, los_enu=los_enu
    )

    onnx_path = tmp_path / f"model_{activation.lower()}.onnx"
    export_mlp_to_onnx(model.weights, onnx_path)
    loaded = load_mlp_from_onnx(onnx_path)
    assert loaded.activation == activation
    assert loaded.input_dim == len(DEFAULT_FEATURE_NAMES)
    assert loaded.output_dim == 2

    py_out = model.predict_raw(X)
    onnx_out = run_onnx_mlp(onnx_path, X)
    assert float(np.max(np.abs(py_out - onnx_out))) < 1e-5

    # Parity vector + YAML config round-trip
    parity_path = tmp_path / "parity.json"
    parity = export_parity_vectors(
        model, X[:12], el_rad[:12], parity_path, onnx_path=str(onnx_path)
    )
    assert len(parity["samples"]) == 12

    yaml_path = tmp_path / "m05_hybrid.yaml"
    save_hybrid_config_yaml(model, yaml_path, onnx_relpath=str(onnx_path))
    reloaded_yaml = load_hybrid_config_yaml(yaml_path)
    assert reloaded_yaml["feature_names"] == list(DEFAULT_FEATURE_NAMES)
    assert reloaded_yaml["conformal"]["scale_h"] >= 1.0
    assert reloaded_yaml["conformal"]["scale_v"] >= 1.0


def test_adversarial_monotone_clamp_1e5_inputs_i3_i5() -> None:
    X, r_gt, el_rad, is_fault, epoch_ids, los_enu = _make_synthetic_gnss_dataset(n_epochs=20)
    model, _ = train_uncertainty_model(
        X,
        r_gt,
        el_rad,
        is_fault,
        cfg=TrainConfig(hidden_dims=(16, 8), max_iter=40, seed=99),
        epoch_ids=epoch_ids,
        los_enu=los_enu,
    )
    report = verify_monotone_clamp_adversarial(model, n_samples=100_000, n_pl_trials=32, seed=2026)
    assert report["passed"] is True
    assert report["all_finite"] is True
    assert report["sigma_ge_floor"] is True
    assert report["pf_in_bounds"] is True
    assert report["min_hpl_margin_m"] >= -1e-9
    assert report["min_vpl_margin_m"] >= -1e-9


def test_split_conformal_calibration_monotone_and_coverage_i5() -> None:
    rng = np.random.default_rng(55)
    n_cal = 200
    # Case 1: Underbounded analytical PL -> conformal scales inflate above 1.0 and reach >= 1-alpha.
    hpl_raw = rng.uniform(3.0, 8.0, size=n_cal)
    vpl_raw = rng.uniform(5.0, 12.0, size=n_cal)
    err_h = hpl_raw * rng.uniform(0.2, 2.8, size=n_cal)
    err_v = vpl_raw * rng.uniform(0.1, 2.2, size=n_cal)
    cal = calibrate_split_conformal(err_h, hpl_raw, err_v, vpl_raw, alpha=0.05, max_scale=10.0)
    assert cal.scale_h >= 1.0
    assert cal.scale_v >= 1.0
    assert cal.cal_h_coverage_scaled >= 0.95
    assert cal.cal_v_coverage_scaled >= 0.95

    # Case 2: Over-conservative analytical PL (raw ratios < 0.5) -> I5 prevents shrinking below 1.0.
    cal_small = calibrate_split_conformal(
        0.3 * hpl_raw, hpl_raw, 0.2 * vpl_raw, vpl_raw, alpha=0.05, max_scale=10.0
    )
    assert cal_small.raw_quantile_h < 1.0
    assert cal_small.raw_quantile_v < 1.0
    assert cal_small.scale_h == 1.0
    assert cal_small.scale_v == 1.0


def test_training_determinism_i8_and_fault_separation() -> None:
    X, r_gt, el_rad, is_fault, epoch_ids, los_enu = _make_synthetic_gnss_dataset(n_epochs=35)
    cfg = TrainConfig(hidden_dims=(16, 8), max_iter=80, seed=42)
    m1, met1 = train_uncertainty_model(
        X,
        r_gt,
        el_rad,
        is_fault,
        floor=PhysicalFloorConfig(),
        cfg=cfg,
        epoch_ids=epoch_ids,
        los_enu=los_enu,
    )
    m2, met2 = train_uncertainty_model(
        X,
        r_gt,
        el_rad,
        is_fault,
        floor=PhysicalFloorConfig(),
        cfg=cfg,
        epoch_ids=epoch_ids,
        los_enu=los_enu,
    )
    assert serialize_mlp_to_onnx_bytes(m1.weights) == serialize_mlp_to_onnx_bytes(m2.weights)
    assert met1.total_loss == pytest.approx(met2.total_loss, rel=0.0, abs=1e-12)
    assert met1.mean_sigma_fault_m > met1.mean_sigma_clean_m * 2.0
    assert met1.mean_pf_fault > met1.mean_pf_clean * 2.0
