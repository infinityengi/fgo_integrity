from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fgo_integrity.features import (
    FEATURE_NAMES,
    GeoBBox,
    bbox_min_distance_m,
    compute_open_sky_cn0_p95,
    detect_clock_reset,
    estimate_anchor_clock_offset,
    extract_trace_features,
    load_splits_config,
    normalize_cn0,
    parse_m02_trace_csv,
    verify_geofence_splits,
    weighted_median,
)
from fgo_integrity.geodesy import C_LIGHT, ecef_to_lla, lla_to_ecef, rot_enu_to_ecef, sagnac_rotate

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_trace_and_gt(
    tmp_path: Path,
    *,
    sat_frame: str = "tx",
    clock_jump_epoch: int | None = None,
    clock_jump_m: float = 299792.458,
) -> tuple[Path, Path]:
    """Create a deterministic 6-epoch synthetic trace + GT TUM with known geometry."""
    origin_ecef = lla_to_ecef(math.radians(22.3012), math.radians(114.1790), 5.0)
    lat0, lon0, _ = ecef_to_lla(origin_ecef)
    r_ne = rot_enu_to_ecef(lat0, lon0)
    lever = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # 8 satellites (5 GPS sys=0, 3 Galileo sys=1) in well-conditioned sky directions.
    sat_specs = [
        # (sys, prn, el_deg, az_deg, cn0_dbhz, multipath_m)
        (0, 1, 68.0, 30.0, 46.0, 0.0),
        (0, 2, 55.0, 140.0, 44.0, 0.1),
        (0, 3, 45.0, 250.0, 43.0, -0.1),
        (0, 4, 22.0, 80.0, 29.0, 22.0),  # NLOS multipath
        (0, 5, 18.0, 310.0, 26.0, 35.0),  # NLOS multipath
        (1, 11, 62.0, 60.0, 45.0, 0.0),
        (1, 12, 48.0, 210.0, 42.0, 0.05),
        (1, 13, 20.0, 340.0, 28.0, 18.0),  # NLOS multipath
    ]

    trace_path = tmp_path / f"trace_{sat_frame}_{clock_jump_epoch}.csv"
    gt_path = tmp_path / f"gt_{sat_frame}_{clock_jump_epoch}.tum"
    t0 = 1700000000.0
    vel_enu = np.array([4.0, 2.0, 0.0], dtype=np.float64)

    with (
        trace_path.open("w", encoding="utf-8") as tf,
        gt_path.open("w", encoding="utf-8") as gf,
    ):
        tf.write(f"ORIGIN,{origin_ecef[0]:.6f},{origin_ecef[1]:.6f},{origin_ecef[2]:.6f}\n")
        tf.write(f"LEVER,{lever[0]:.6f},{lever[1]:.6f},{lever[2]:.6f}\n")
        tf.write(f"SAT_FRAME,{sat_frame}\n")
        tf.write(
            f"INIT,{t0:.6f},0.0,0.0,0.0,{vel_enu[0]:.6f},{vel_enu[1]:.6f},{vel_enu[2]:.6f},"
            "0.0,0.0,0.0,1.0\n"
        )
        for k in range(6):
            t_s = t0 + float(k)
            pos_enu = vel_enu * float(k)
            p_rx = origin_ecef + r_ne @ pos_enu
            gf.write(f"{t_s:.6f} {pos_enu[0]:.6f} {pos_enu[1]:.6f} {pos_enu[2]:.6f} 0 0 0 1\n")

            clk_gps = 1200.0 + 3.0 * k
            clk_gal = -850.0 + 3.0 * k
            if clock_jump_epoch is not None and k >= clock_jump_epoch:
                clk_gps += clock_jump_m
                clk_gal += clock_jump_m

            for sys_id, prn, el_deg, az_deg, cn0, mp_m in sat_specs:
                el_rad = math.radians(el_deg)
                az_rad = math.radians(az_deg)
                u_enu = np.array(
                    [
                        math.cos(el_rad) * math.sin(az_rad),
                        math.cos(el_rad) * math.cos(az_rad),
                        math.sin(el_rad),
                    ],
                    dtype=np.float64,
                )
                u_ecef = r_ne @ u_enu
                sat_pos_sagnac = p_rx + 2.2e7 * u_ecef
                tau = float(np.linalg.norm(sat_pos_sagnac - p_rx)) / C_LIGHT
                # Inverse Sagnac rotation to get tx-frame sat position.
                sat_pos_tx = sagnac_rotate(sat_pos_sagnac, -tau)
                sat_pos_out = sat_pos_sagnac if sat_frame == "sagnac" else sat_pos_tx

                clk_true = clk_gps if sys_id == 0 else clk_gal
                geom = float(np.linalg.norm(sat_pos_sagnac - p_rx))
                pr_m = geom + clk_true + mp_m
                rr_mps = float(u_ecef @ (np.zeros(3) - r_ne @ vel_enu)) + 3.0

                tf.write(
                    f"OBS,{t_s:.6f},{sys_id},{prn},0,{pr_m:.6f},{rr_mps:.6f},"
                    f"{sat_pos_out[0]:.6f},{sat_pos_out[1]:.6f},{sat_pos_out[2]:.6f},"
                    "0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.1,"
                    f"{cn0:.3f},{el_rad:.6f},{az_rad:.6f},0\n"
                )
    return trace_path, gt_path


def test_anchor_clock_recovery_rejects_nlos_multipath() -> None:
    true_clk = 4321.5
    # 3 open-sky anchors (el > 35, cn0 > 40) + 3 heavy NLOS satellites
    y = np.array(
        [
            true_clk + 0.05,
            true_clk - 0.04,
            true_clk + 0.01,
            true_clk + 25.0,
            true_clk + 42.0,
            true_clk + 60.0,
        ]
    )
    el = np.deg2rad([70.0, 52.0, 40.0, 22.0, 18.0, 15.0])
    cn0 = np.array([46.0, 44.0, 42.0, 28.0, 24.0, 21.0])

    res = estimate_anchor_clock_offset(y, el, cn0)
    assert res.tier == "anchor_huber"
    assert res.num_anchors == 3
    assert res.converged
    assert abs(res.clock_offset_m - true_clk) < 0.05
    assert np.allclose(res.residuals_m[3:], [25.0, 42.0, 60.0], atol=0.1)


def test_anchor_clock_fallback_tiers_are_deterministic() -> None:
    true_clk = -150.0
    # 0 strict anchors, 3 relaxed anchors -> relaxed_huber
    y_rel = np.array([true_clk + 0.2, true_clk - 0.1, true_clk + 0.0, true_clk + 30.0])
    el_rel = np.deg2rad([30.0, 28.0, 26.0, 12.0])
    cn0_rel = np.array([38.0, 36.0, 34.0, 20.0])
    res_rel = estimate_anchor_clock_offset(y_rel, el_rel, cn0_rel)
    assert res_rel.tier == "relaxed_huber"
    assert res_rel.num_anchors == 0
    assert abs(res_rel.clock_offset_m - true_clk) < 0.25

    # All low-el/low-cn0 -> all_sat_huber
    res_all = estimate_anchor_clock_offset(
        np.array([10.0, 10.2, 45.0]), np.deg2rad([15.0, 14.0, 12.0]), np.array([25.0, 24.0, 20.0])
    )
    assert res_all.tier == "all_sat_huber"
    assert abs(res_all.clock_offset_m - 10.1) < 1.0

    # Empty / non-finite
    res_empty = estimate_anchor_clock_offset(np.array([np.nan]), np.array([0.5]), np.array([40.0]))
    assert res_empty.tier == "empty"
    assert not res_empty.converged

    # Exact weighted median tie check
    assert weighted_median(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest.approx(2.0)


def test_clock_jump_resilience_and_sagnac_consistency(tmp_path: Path) -> None:
    tr_clean_p, gt_p = _write_synthetic_trace_and_gt(
        tmp_path, sat_frame="tx", clock_jump_epoch=None
    )
    tr_jump_p, _ = _write_synthetic_trace_and_gt(tmp_path, sat_frame="tx", clock_jump_epoch=3)
    tr_sag_p, _ = _write_synthetic_trace_and_gt(tmp_path, sat_frame="sagnac", clock_jump_epoch=None)

    from fgo_integrity.mcap_io import read_tum_file

    gt_t, gt_pos, gt_quat = read_tum_file(gt_p)
    ds_clean, _, _ = extract_trace_features(parse_m02_trace_csv(tr_clean_p), gt_t, gt_pos, gt_quat)
    ds_jump, _, _ = extract_trace_features(parse_m02_trace_csv(tr_jump_p), gt_t, gt_pos, gt_quat)
    ds_sag, _, _ = extract_trace_features(parse_m02_trace_csv(tr_sag_p), gt_t, gt_pos, gt_quat)

    # Clock jump detected specifically at epoch 3, yet r_gt_m and pr_prior_innov_m are invariant!
    assert np.sum(ds_clean.clock_reset_detected) == 0
    assert np.all(ds_jump.clock_reset_detected[ds_jump.epoch_idx == 3] == 1)
    assert np.allclose(ds_clean.r_gt_m, ds_jump.r_gt_m, atol=1e-5)
    assert np.allclose(ds_clean.X[:, 3], ds_jump.X[:, 3], atol=1e-3)

    # Standalone detect_clock_reset check
    prev_map = {(0, 1, 0): 2.0e7, (0, 2, 0): 2.1e7}
    curr_map = {(0, 1, 0): 2.0e7 + 299792.458, (0, 2, 0): 2.1e7 + 299792.458}
    is_rst, med = detect_clock_reset(prev_map, curr_map)
    assert is_rst
    assert abs(med - 299792.458) < 1e-6

    # SAT_FRAME tx vs sagnac yields identical GT residuals and features (D10)
    assert np.allclose(ds_clean.r_gt_m, ds_sag.r_gt_m, atol=1e-3)
    assert np.allclose(ds_clean.X, ds_sag.X, atol=1e-3)


def test_receiver_normalized_cn0_aligns_shifted_receivers() -> None:
    el = np.deg2rad([60.0, 50.0, 45.0, 40.0, 20.0, 15.0])
    cn0_ublox = np.array([45.0, 44.0, 42.0, 40.0, 30.0, 26.0])
    cn0_phone = cn0_ublox - 8.0

    p95_u = compute_open_sky_cn0_p95(cn0_ublox, el)
    p95_p = compute_open_sky_cn0_p95(cn0_phone, el)
    assert p95_u - p95_p == pytest.approx(8.0, abs=1e-9)
    assert np.allclose(normalize_cn0(cn0_ublox, p95_u), normalize_cn0(cn0_phone, p95_p), atol=1e-9)


def test_geofence_enforcement_passes_real_splits_and_catches_violations() -> None:
    splits_cfg = load_splits_config(REPO_ROOT / "data" / "splits.yaml")
    audit = verify_geofence_splits(splits_cfg)
    assert audit.passed, f"Unexpected violations: {audit.violations}"
    assert audit.min_distance_m >= 500.0
    assert splits_cfg["datasets"]["urbannav_hk_harsh_mongkok"]["split"] == "test"

    # Violation 1: train bbox within 300 m of Mong Kok
    bad_near: dict[str, Any] = copy.deepcopy(splits_cfg)
    bad_near["datasets"]["urbannav_hk_medium"]["bbox_deg"]["lat_max"] = 22.3155
    bad_near["datasets"]["urbannav_hk_medium"]["bbox_deg"]["lon_min"] = 114.1680
    res_near = verify_geofence_splits(bad_near)
    assert not res_near.passed
    assert any("Geofence violation" in v for v in res_near.violations)

    # Violation 2: Mong Kok moved out of test into train
    bad_mk: dict[str, Any] = copy.deepcopy(splits_cfg)
    bad_mk["datasets"]["urbannav_hk_harsh_mongkok"]["split"] = "train"
    res_mk = verify_geofence_splits(bad_mk)
    assert not res_mk.passed
    assert any("urbannav_hk_harsh_mongkok" in v for v in res_mk.violations)

    # Violation 3: actual sample GPS point inside Mong Kok buffer
    sample_inside = np.array([[22.3185, 114.1695]], dtype=np.float64)
    res_pt = verify_geofence_splits(splits_cfg, sample_latlon_by_split={"train": sample_inside})
    assert not res_pt.passed
    assert any("Sample geofence violation" in v for v in res_pt.violations)

    # Violation 4: buffer < 500 m
    bad_buf: dict[str, Any] = copy.deepcopy(splits_cfg)
    bad_buf["geofence_buffer_m"] = 250.0
    assert not verify_geofence_splits(bad_buf).passed

    # Violation 5: temporal split gap < smoother_lag_window_s
    bad_gap: dict[str, Any] = copy.deepcopy(splits_cfg)
    bad_gap["datasets"]["urbannav_hk_medium"]["temporal_splits"]["val"]["t_start_s"] = 135.0
    assert not verify_geofence_splits(bad_gap).passed

    # Overlapping bboxes have exact 0.0 m distance
    b = GeoBBox(22.30, 22.31, 114.17, 114.18)
    assert bbox_min_distance_m(b, b) == 0.0


def test_deterministic_export_and_schema_contract(tmp_path: Path) -> None:
    tr_p, gt_p = _write_synthetic_trace_and_gt(tmp_path, sat_frame="tx")
    from fgo_integrity.mcap_io import read_tum_file

    gt_t, gt_pos, gt_quat = read_tum_file(gt_p)
    ds1, _, _ = extract_trace_features(parse_m02_trace_csv(tr_p), gt_t, gt_pos, gt_quat)
    ds2, _, _ = extract_trace_features(parse_m02_trace_csv(tr_p), gt_t, gt_pos, gt_quat)

    assert ds1.X.dtype == np.float32
    assert ds1.X.shape[1] == len(FEATURE_NAMES) == 10
    assert np.array_equal(ds1.X, ds2.X)
    assert np.array_equal(ds1.r_gt_m, ds2.r_gt_m)

    p1 = ds1.save_schema_json(tmp_path / "s1.json")
    p2 = ds2.save_schema_json(tmp_path / "s2.json")
    assert p1.read_bytes() == p2.read_bytes()

    schema = json.loads(p1.read_text(encoding="utf-8"))
    assert schema["feature_names"] == list(FEATURE_NAMES)
    assert schema["feature_dim"] == 10
    assert schema["dtype"] == "float32"

    npz_p = ds1.save_npz(tmp_path / "f.npz")
    loaded = np.load(npz_p)
    assert loaded["X"].dtype == np.float32
    assert "az_rad" in loaded.files
    assert loaded["X"].shape == ds1.X.shape
