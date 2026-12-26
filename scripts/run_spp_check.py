#!/usr/bin/env python3
"""Run WLS SPP sanity check on RINEX obs/nav or MCAP+nav against TUM GT."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fgo_integrity.mcap_io import read_gnss_mcap, read_tum_file
from fgo_integrity.rinex import parse_rinex3_nav, parse_rinex3_obs
from fgo_integrity.spp import evaluate_spp_trajectory, solve_spp_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPS+Galileo WLS SPP check (< 3 m gate).")
    parser.add_argument("obs_or_mcap", type=Path, help="RINEX 3.xx obs file or .mcap bag.")
    parser.add_argument("nav", type=Path, help="RINEX 3.xx navigation file.")
    parser.add_argument("--gt-tum", type=Path, default=None, help="Optional ENU TUM GT file.")
    parser.add_argument(
        "--origin-ecef",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional WGS-84 ECEF origin [m] matching the --gt-tum ENU anchor.",
    )
    parser.add_argument("--min-el-deg", type=float, default=10.0)
    args = parser.parse_args()

    if args.obs_or_mcap.suffix.lower() == ".mcap":
        epochs = [m.epoch for m in read_gnss_mcap(args.obs_or_mcap)]
    else:
        epochs = parse_rinex3_obs(args.obs_or_mcap)

    ephem = parse_rinex3_nav(args.nav)
    origin_ecef = (
        None if args.origin_ecef is None else np.asarray(args.origin_ecef, dtype=np.float64)
    )
    results = solve_spp_sequence(
        epochs, ephem, origin_ecef=origin_ecef, min_elevation_deg=args.min_el_deg
    )
    converged = [r for r in results if r.converged]
    output: dict[str, object] = {
        "num_epochs": len(epochs),
        "num_converged": len(converged),
        "num_clock_jumps": sum(1 for r in results if r.clock_jump),
    }

    if args.gt_tum is not None:
        gt_t, gt_enu, _ = read_tum_file(args.gt_tum)
        summary = evaluate_spp_trajectory(results, gt_t, gt_enu)
        output["eval"] = asdict(summary)
        print(json.dumps(output, indent=2))
        if not summary.passed_3m_gate:
            sys.exit(1)
        return

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
