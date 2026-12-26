"""Command-line entry point for the fgo_integrity Python reference package."""

from __future__ import annotations

import argparse
import json

from fgo_integrity.synthetic_sim import run_synthetic_spoof_benchmark


def main() -> None:
    """Run CLI subcommands."""
    parser = argparse.ArgumentParser(prog="fgo-integrity")
    sub = parser.add_subparsers(dest="cmd", required=True)
    smoke = sub.add_parser("smoke", help="Run synthetic 3D spoofing smoke benchmark.")
    smoke.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.cmd == "smoke":
        res = run_synthetic_spoof_benchmark(seed=args.seed)
        summary = {
            "note": "SYNTHETIC_SMOKE_ONLY (not real UrbanNav/Jammertest data)",
            "seed": res.seed,
            "spoof_window_s": [res.spoof_start_s, res.spoof_end_s],
            "variants": {
                v.name: {
                    "ate_h_m": round(v.ate_h_m, 3),
                    "max_err_h_m": round(v.max_err_h_m, 3),
                    "bounding_rate": round(v.bounding_rate, 4),
                    "availability_rate": round(v.availability_rate, 4),
                    "mi_count": v.mi_count,
                    "hmi_count": v.hmi_count,
                    "detection_delay_s": v.detection_delay_s,
                }
                for v in (res.m0, res.m2, res.m3)
            },
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
