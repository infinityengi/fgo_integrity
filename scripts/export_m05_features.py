#!/usr/bin/env python3
"""Export M05 per-observation GNSS feature dataset & locked schema JSON.

Clean-room Apache-2.0 exporter implementing SPEC.md §5 & Invariant I6:
  - Audits >= 500 m geographic geofence separation against held-out test sets
    (UrbanNav-HK Harsh-Urban-1 / Mong Kok strictly held out in test).
  - Extracts anchor-satellite GT clock residuals and online float32 features
    from real UrbanNav-HK Medium-Urban-1 (clean + M03 synthetic attacks via
    InterferenceInjector) into gitignored ``data/processed/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fgo_integrity.features import (
    FeatureDataset,
    assign_temporal_split,
    concat_feature_datasets,
    extract_trace_features,
    load_splits_config,
    parse_m02_trace_csv,
    trajectory_enu_to_latlon_deg,
    verify_geofence_splits,
)
from fgo_integrity.interference import (
    InterferenceConfig,
    InterferenceInjector,
    load_interference_config,
)
from fgo_integrity.mcap_io import read_tum_file


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _train_attack_configs() -> list[InterferenceConfig]:
    """Return deterministic training-only synthetic attack configs inside train [375, 786] s."""
    return [
        InterferenceConfig(
            name="gradual_pulloff",
            mode="gradual_pulloff",
            seed=101,
            t_start_s=430.0,
            t_end_s=630.0,
            target_mode="highest_el_single_sat",
            params={"ramp_rate_mps": 0.5, "max_bias_m": 60.0, "apply_doppler": True},
        ),
        InterferenceConfig(
            name="instant_jump",
            mode="instant_jump",
            seed=102,
            t_start_s=450.0,
            t_end_s=600.0,
            target_mode="highest_el_single_sat",
            params={"jump_m": 35.0},
        ),
        InterferenceConfig(
            name="broadband_jam",
            mode="broadband_jam",
            seed=103,
            t_start_s=500.0,
            t_end_s=650.0,
            target_mode="all",
            params={
                "cn0_drop_db": 14.0,
                "pr_noise_std_m": 8.0,
                "rr_noise_std_mps": 0.4,
                "cn0_loss_threshold_dbhz": 15.0,
            },
        ),
        InterferenceConfig(
            name="clock_push",
            mode="clock_push",
            seed=104,
            t_start_s=520.0,
            t_end_s=670.0,
            target_mode="all",
            params={
                "jump_m": 0.0,
                "ramp_rate_mps": 1.5,
                "max_bias_m": 120.0,
                "apply_doppler": True,
            },
        ),
    ]


def export_m05_dataset(
    *,
    trace_csv: Path,
    gt_tum: Path,
    splits_yaml: Path,
    interference_dir: Path,
    out_dir: Path,
    dataset_id: str = "urbannav_hk_medium",
    include_attacks: bool = True,
) -> dict[str, Any]:
    """Run I6 geofence audit and export M05 features + schema to ``out_dir``."""
    splits_cfg = load_splits_config(splits_yaml)
    ds_cfg = splits_cfg["datasets"][dataset_id]
    temporal_splits = ds_cfg["temporal_splits"]

    trace_clean = parse_m02_trace_csv(trace_csv)
    gt_t, gt_pos, gt_quat = read_tum_file(gt_tum)

    # Verify Invariant I6 geofence against actual GT trajectory coordinates.
    t0 = trace_clean.epochs[0].timestamp_s
    gt_latlon = trajectory_enu_to_latlon_deg(gt_pos, trace_clean.origin_ecef_m)
    gt_split_labels = np.array(
        [assign_temporal_split(float(t - t0), temporal_splits) for t in gt_t], dtype=str
    )
    latlon_by_split = {
        sp: gt_latlon[gt_split_labels == sp]
        for sp in ("train", "cal", "val", "guard")
        if np.any(gt_split_labels == sp)
    }
    audit = verify_geofence_splits(splits_cfg, sample_latlon_by_split=latlon_by_split)
    if not audit.passed:
        raise ValueError(f"Invariant I6 geofence audit FAILED: {audit.violations}")

    # 1. Extract clean real trace (all splits) & lock clean GT clock + open-sky C/N0 P95.
    ds_clean, clean_clk, clean_pr = extract_trace_features(
        trace_clean,
        gt_t,
        gt_pos,
        gt_quat,
        temporal_splits=temporal_splits,
        scenario="clean",
    )
    cn0_p95 = ds_clean.cn0_p95_open_sky_dbhz
    datasets: list[FeatureDataset] = [ds_clean]

    # 2. Extract deterministic synthetic attack traces (disjoint train vs val windows/seeds).
    if include_attacks:
        with tempfile.TemporaryDirectory(prefix="fgo_m05_attacks_") as tmpdir:
            tmp_path = Path(tmpdir)
            for cfg in _train_attack_configs():
                att_csv = tmp_path / f"train_{cfg.name}.csv"
                InterferenceInjector(cfg).inject_trace_csv(trace_csv, att_csv)
                tr_att = parse_m02_trace_csv(att_csv)
                ds_att, _, _ = extract_trace_features(
                    tr_att,
                    gt_t,
                    gt_pos,
                    gt_quat,
                    temporal_splits=temporal_splits,
                    scenario=cfg.name,
                    cn0_p95_open_sky_dbhz=cn0_p95,
                    clean_clock_ref=clean_clk,
                    clean_pr_ref=clean_pr,
                    keep_splits={"train"},
                )
                datasets.append(ds_att)

            for fname in (
                "gradual_pulloff.yaml",
                "instant_jump.yaml",
                "broadband_jam.yaml",
                "clock_push.yaml",
            ):
                cfg_path = interference_dir / fname
                if not cfg_path.exists():
                    continue
                cfg = load_interference_config(cfg_path)
                att_csv = tmp_path / f"val_{cfg.name}.csv"
                InterferenceInjector(cfg).inject_trace_csv(trace_csv, att_csv)
                tr_att = parse_m02_trace_csv(att_csv)
                ds_att, _, _ = extract_trace_features(
                    tr_att,
                    gt_t,
                    gt_pos,
                    gt_quat,
                    temporal_splits=temporal_splits,
                    scenario=cfg.name,
                    cn0_p95_open_sky_dbhz=cn0_p95,
                    clean_clock_ref=clean_clk,
                    clean_pr_ref=clean_pr,
                    keep_splits={"val"},
                )
                datasets.append(ds_att)

    merged = concat_feature_datasets(datasets)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = merged.save_npz(out_dir / "m05_features.npz")
    csv_path = merged.save_csv(out_dir / "m05_features.csv")
    pq_path = merged.save_parquet_if_available(out_dir / "m05_features.parquet")

    dataset_files: dict[str, str] = {
        "npz": str(npz_path),
        "csv": str(csv_path),
    }
    if pq_path is not None:
        dataset_files["parquet"] = str(pq_path)

    schema_path = merged.save_schema_json(
        out_dir / "m05_feature_schema.json",
        dataset_files=dataset_files,
        geofence_audit=audit,
    )
    return {
        "schema_json": str(schema_path),
        "dataset_files": dataset_files,
        "npz_sha256": _sha256_file(npz_path),
        "csv_sha256": _sha256_file(csv_path),
        "schema_sha256": _sha256_file(schema_path),
        "num_rows": int(merged.X.shape[0]),
        "feature_dim": int(merged.X.shape[1]),
        "cn0_p95_open_sky_dbhz": float(merged.cn0_p95_open_sky_dbhz),
        "fault_rate": float(np.mean(merged.is_fault_label)),
        "attacked_rate": float(np.mean(merged.is_attacked)),
        "geofence_min_distance_m": float(audit.min_distance_m),
        "geofence_passed": bool(audit.passed),
        "split_counts": merged.to_schema_dict()["split_counts"],
        "scenario_counts": merged.to_schema_dict()["scenario_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export M05 GNSS feature dataset and schema.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("data/mcap/urbannav_hk_medium/m02_trace.csv"),
        help="Input clean m02_trace.csv path.",
    )
    parser.add_argument(
        "--gt-tum",
        type=Path,
        default=Path("data/mcap/urbannav_hk_medium/gt_enu.tum"),
        help="Ground-truth ENU TUM trajectory path.",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits.yaml"),
        help="Geofenced split configuration YAML.",
    )
    parser.add_argument(
        "--interference-dir",
        type=Path,
        default=Path("configs/interference"),
        help="Directory of M03 interference YAML profiles.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Gitignored output directory for features and schema JSON.",
    )
    parser.add_argument(
        "--no-attacks",
        action="store_true",
        help="Export clean observations only (skip synthetic attack injection).",
    )
    args = parser.parse_args()

    summary = export_m05_dataset(
        trace_csv=args.trace,
        gt_tum=args.gt_tum,
        splits_yaml=args.splits,
        interference_dir=args.interference_dir,
        out_dir=args.out_dir,
        include_attacks=not args.no_attacks,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
