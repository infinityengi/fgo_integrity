#!/usr/bin/env python3
"""Convert a GVINS ROS 1 bag v2.0 into MCAP v0 (+ RTK-Fixed TUM GT)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fgo_integrity.gvins import convert_gvins_bag_to_mcap


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GVINS ROS 1 .bag to MCAP v0.")
    parser.add_argument("bag", type=Path, help="Input GVINS ROS 1 .bag file.")
    parser.add_argument("out_mcap", type=Path, help="Output .mcap path.")
    parser.add_argument("--out-gt-tum", type=Path, default=None, help="Optional RTK-Fixed TUM GT.")
    parser.add_argument("--max-h-acc-m", type=float, default=0.05)
    args = parser.parse_args()

    summary = convert_gvins_bag_to_mcap(
        args.bag, args.out_mcap, out_gt_tum=args.out_gt_tum, max_h_acc_m=args.max_h_acc_m
    )
    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()
