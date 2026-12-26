#!/usr/bin/env python3
"""Extract a calibrated Jammertest-style YAML interference profile from clean vs jammed C/N0 logs.

Accepts either simple two-column CSVs (``timestamp_s,cn0_dbhz``) or ``m02_trace.csv``
files containing ``OBS,...`` rows, and writes a YAML profile compatible with
:class:`fgo_integrity.interference.InterferenceConfig`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]


def load_cn0_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(timestamps_s, cn0_dbhz)`` arrays from a simple CSV or ``m02_trace.csv``."""
    timestamps: list[float] = []
    cn0_values: list[float] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        first_non_comment = ""
        lines = fh.readlines()

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_non_comment = stripped
        break

    is_m02_trace = first_non_comment.startswith(
        ("ORIGIN,", "LEVER,", "SAT_FRAME,", "INIT,", "IMU,", "OBS,")
    )

    if is_m02_trace:
        for line in lines:
            if not line.startswith("OBS,"):
                continue
            parts = line.rstrip("\r\n").split(",")
            if len(parts) >= 23:
                timestamps.append(float(parts[1]))
                cn0_values.append(float(parts[19]))
    else:
        reader = csv.DictReader(
            line for line in lines if line.strip() and not line.lstrip().startswith("#")
        )
        for row in reader:
            ts_val = row.get("timestamp_s")
            cn0_val = row.get("cn0_dbhz")
            if ts_val is None or cn0_val is None:
                continue
            timestamps.append(float(ts_val))
            cn0_values.append(float(cn0_val))

    if not timestamps:
        msg = f"No valid C/N0 observations found in {path}"
        raise ValueError(msg)

    return np.asarray(timestamps, dtype=np.float64), np.asarray(cn0_values, dtype=np.float64)


def build_calibrated_profile(
    clean_path: Path,
    jammed_path: Path,
    *,
    name: str = "jt25_calibrated",
    mode: str = "broadband_jam",
    reference: str = "FGI Jammertest 2025 empirical C/N0 calibration",
    seed: int = 42,
    drop_detect_db: float = 3.0,
) -> dict[str, Any]:
    """Compute a calibrated interference profile dictionary from clean and jammed logs."""
    _clean_t, clean_cn0 = load_cn0_series(clean_path)
    jam_t, jam_cn0 = load_cn0_series(jammed_path)

    baseline_cn0 = float(np.median(clean_cn0))
    t0 = float(np.min(jam_t))
    t_rel = jam_t - t0

    drops = baseline_cn0 - jam_cn0
    active_mask = drops >= drop_detect_db

    if np.any(active_mask):
        t_start_s = float(np.min(t_rel[active_mask]))
        t_end_s = float(np.max(t_rel[active_mask]))
        cn0_drop_db = float(np.percentile(drops[active_mask], 90.0))
        min_active_cn0 = float(np.min(jam_cn0[active_mask]))
    else:
        t_start_s = 0.0
        t_end_s = float(np.max(t_rel))
        cn0_drop_db = max(0.0, float(np.median(drops)))
        min_active_cn0 = float(np.min(jam_cn0))

    # Empirical thermal-noise scaling heuristic for pseudorange & Doppler std
    pr_noise_std_m = round(max(1.0, 0.5 * cn0_drop_db), 3)
    rr_noise_std_mps = round(max(0.05, 0.025 * cn0_drop_db), 3)
    cn0_loss_threshold_dbhz = round(max(12.0, min(20.0, min_active_cn0 + 1.0)), 3)

    params: dict[str, Any] = {
        "cn0_drop_db": round(max(0.0, cn0_drop_db), 3),
        "pr_noise_std_m": pr_noise_std_m,
        "rr_noise_std_mps": rr_noise_std_mps,
        "cn0_loss_threshold_dbhz": cn0_loss_threshold_dbhz,
    }
    if mode == "swept_jam":
        params["sweep_period_s"] = round(max(10.0, 0.25 * max(1.0, t_end_s - t_start_s)), 3)

    return {
        "name": name,
        "mode": mode,
        "calibration_source": "empirical_cn0_extract",
        "reference": reference,
        "seed": int(seed),
        "t_start_s": round(t_start_s, 3),
        "t_end_s": round(t_end_s, 3),
        "target_mode": "all",
        "target_sys": None,
        "target_prns": [],
        "target_count": 1,
        "params": params,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a calibrated Jammertest YAML interference profile from clean vs jammed C/N0 logs."
    )
    parser.add_argument(
        "--clean", type=Path, required=True, help="Clean reference CSV or m02_trace.csv."
    )
    parser.add_argument("--jammed", type=Path, required=True, help="Jammed CSV or m02_trace.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output YAML profile path.")
    parser.add_argument("--name", type=str, default="jt25_calibrated", help="Scenario name.")
    parser.add_argument(
        "--mode",
        type=str,
        default="broadband_jam",
        choices=["broadband_jam", "swept_jam"],
        help="Target jammer model mode.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="FGI Jammertest 2025 empirical C/N0 calibration",
        help="Provenance reference string.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Default RNG seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = build_calibrated_profile(
        args.clean,
        args.jammed,
        name=args.name,
        mode=args.mode,
        reference=args.reference,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
