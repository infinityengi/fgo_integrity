#!/usr/bin/env python3
"""Convert NovAtel SPAN-CPT ground truth to ENU TUM format with yaw check."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from fgo_integrity.mcap_io import parse_novatel_span_txt, write_tum_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert NovAtel SPAN-CPT GT to ENU TUM.")
    parser.add_argument("input_gt", type=Path, help="Path to NovAtel SPAN-CPT text/CSV file.")
    parser.add_argument("out_tum", type=Path, help="Output ENU TUM file.")
    args = parser.parse_args()

    gt = parse_novatel_span_txt(args.input_gt)
    write_tum_file(args.out_tum, gt.timestamps_s, gt.pos_enu_m, gt.quat_xyzw)
    print(
        json.dumps(
            {
                "num_poses": int(gt.timestamps_s.size),
                "origin_ecef_m": gt.origin_ecef_m.tolist(),
                "yaw_check": asdict(gt.yaw_check),
            },
            indent=2,
        )
    )
    if not gt.yaw_check.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
