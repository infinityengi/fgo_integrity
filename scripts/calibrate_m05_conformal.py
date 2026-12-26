#!/usr/bin/env python3
"""Calibrate frozen offline split-conformal scales (s_h, s_v >= 1.0) on cal split.

Reads per-epoch integrity telemetry JSONL from ``m02_headless_runner --variant m3_hybrid``
(evaluated with uncalibrated conformal scale = 1.0), matches timestamps against ground
truth TUM, restricts strictly to the held-out ``cal`` temporal window from
``data/splits.yaml`` (zero test/val leakage, Invariant I6), computes split-conformal
inflation factors ``s_off_h >= 1.0`` and ``s_off_v >= 1.0`` (Invariant I5), and freezes
them into ``configs/m05_hybrid.yaml``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

from fgo_integrity.mcap_io import read_tum_file
from fgo_integrity.uncertainty_model import calibrate_split_conformal, load_hybrid_config_yaml


def _load_cal_window(splits_yaml: Path, dataset_key: str) -> tuple[float, float]:
    doc = yaml.safe_load(splits_yaml.read_text(encoding="utf-8"))
    cal = doc["datasets"][dataset_key]["temporal_splits"]["cal"]
    return float(cal["t_start_s"]), float(cal["t_end_s"])


def _load_jsonl_epochs(
    jsonl_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ts: list[float] = []
    pos: list[list[float]] = []
    hpl_raw: list[float] = []
    vpl_raw: list[float] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        t = float(rec["t"])
        p = rec["pos_enu"]
        # Prefer explicit pre-conformal fields if logged by m02_headless_runner.
        h = float(rec.get("hpl_unscaled_m", rec.get("hpl_raw_m", rec["hpl_m"])))
        v = float(rec.get("vpl_unscaled_m", rec.get("vpl_raw_m", rec["vpl_m"])))
        ts.append(t)
        pos.append([float(p[0]), float(p[1]), float(p[2])])
        hpl_raw.append(h)
        vpl_raw.append(v)
    if not ts:
        raise ValueError(f"No epochs loaded from {jsonl_path}.")
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(hpl_raw, dtype=np.float64),
        np.asarray(vpl_raw, dtype=np.float64),
    )


def _match_gt_errors(
    est_t: np.ndarray,
    est_pos: np.ndarray,
    gt_t: np.ndarray,
    gt_pos: np.ndarray,
    max_dt_s: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(gt_t)
    gt_ts = gt_t[order]
    gt_ps = gt_pos[order]
    idx_hi = np.searchsorted(gt_ts, est_t)

    matched_mask = np.zeros(est_t.size, dtype=bool)
    err_h = np.zeros(est_t.size, dtype=np.float64)
    err_v = np.zeros(est_t.size, dtype=np.float64)
    for i, t_est in enumerate(est_t):
        hi = int(idx_hi[i])
        lo = hi - 1
        cands = [j for j in (lo, hi) if 0 <= j < gt_ts.size]
        if not cands:
            continue
        best = min(cands, key=lambda j: abs(float(gt_ts[j] - t_est)))
        if abs(float(gt_ts[best] - t_est)) <= max_dt_s:
            diff = est_pos[i] - gt_ps[best]
            matched_mask[i] = True
            err_h[i] = float(np.hypot(diff[0], diff[1]))
            err_v[i] = float(abs(diff[2]))
    return matched_mask, err_h, err_v


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze offline split-conformal scales s_h, s_v >= 1.0 on cal split."
    )
    parser.add_argument("--jsonl", type=Path, required=True, help="Uncalibrated M3_hybrid JSONL.")
    parser.add_argument("--gt-tum", type=Path, required=True, help="Ground-truth ENU TUM file.")
    parser.add_argument("--splits-yaml", type=Path, default=Path("data/splits.yaml"))
    parser.add_argument("--dataset-key", type=str, default="urbannav_hk_medium")
    parser.add_argument("--config-yaml", type=Path, default=Path("configs/m05_hybrid.yaml"))
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="Target miscoverage (default 0.05)."
    )
    parser.add_argument(
        "--max-scale", type=float, default=10.0, help="Upper conformal cap (default 10.0)."
    )
    parser.add_argument(
        "--max-dt", type=float, default=0.05, help="GT timestamp match tolerance [s]."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print calibration without updating YAML."
    )
    args = parser.parse_args()

    t_start_rel, t_end_rel = _load_cal_window(args.splits_yaml, args.dataset_key)
    est_t, est_pos, hpl_raw, vpl_raw = _load_jsonl_epochs(args.jsonl)
    gt_t, gt_pos, _ = read_tum_file(args.gt_tum)

    t0 = float(est_t[0])
    t_rel = est_t - t0
    in_cal = (t_rel >= t_start_rel) & (t_rel <= t_end_rel)
    matched, err_h, err_v = _match_gt_errors(est_t, est_pos, gt_t, gt_pos, max_dt_s=args.max_dt)
    sel = in_cal & matched
    if not np.any(sel):
        raise ValueError(
            f"Zero matched calibration epochs in t_rel=[{t_start_rel}, {t_end_rel}] s."
        )

    res = calibrate_split_conformal(
        err_h[sel],
        hpl_raw[sel],
        err_v[sel],
        vpl_raw[sel],
        alpha=args.alpha,
        max_scale=args.max_scale,
    )

    cal_summary: dict[str, Any] = {
        "frozen": True,
        "dataset_key": args.dataset_key,
        "cal_window_t_rel_s": [t_start_rel, t_end_rel],
        "scale_h": res.scale_h,
        "scale_v": res.scale_v,
        "alpha": res.alpha,
        "n_cal": res.n_cal,
        "raw_quantile_h": res.raw_quantile_h,
        "raw_quantile_v": res.raw_quantile_v,
        "cal_h_coverage_raw": res.cal_h_coverage_raw,
        "cal_v_coverage_raw": res.cal_v_coverage_raw,
        "cal_h_coverage_scaled": res.cal_h_coverage_scaled,
        "cal_v_coverage_scaled": res.cal_v_coverage_scaled,
        "max_scale": res.max_scale,
    }

    if not args.dry_run and args.config_yaml.exists():
        cfg = load_hybrid_config_yaml(args.config_yaml)
        cfg["conformal"] = cal_summary
        args.config_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print(json.dumps(cal_summary, indent=2))


if __name__ == "__main__":
    main()
