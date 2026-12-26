#!/usr/bin/env python3
"""Convert RINEX 3.xx obs (+ optional nav) into a ROS 2 MCAP v0 bag."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fgo_integrity.mcap_io import write_rinex_epochs_to_mcap
from fgo_integrity.rinex import detect_clock_jumps, parse_rinex3_obs


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RINEX 3.xx observations to MCAP v0.")
    parser.add_argument("obs", type=Path, help="Path to RINEX 3.xx observation file.")
    parser.add_argument("out_mcap", type=Path, help="Output .mcap path.")
    parser.add_argument("--topic", default="/gnss/obs", help="Output ROS 2 GNSS topic.")
    parser.add_argument("--frame-id", default="gnss_antenna")
    parser.add_argument("--leap-seconds", type=float, default=18.0)
    args = parser.parse_args()

    epochs = parse_rinex3_obs(args.obs, leap_seconds=args.leap_seconds)
    jumps = detect_clock_jumps(epochs)
    summary = write_rinex_epochs_to_mcap(
        epochs, args.out_mcap, gnss_topic=args.topic, frame_id=args.frame_id
    )
    print(
        json.dumps(
            {
                "num_epochs": len(epochs),
                "clock_jumps": [asdict(j) for j in jumps],
                "mcap": asdict(summary),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
