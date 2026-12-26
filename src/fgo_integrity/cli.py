"""Command-line entry point for the fgo_integrity Python reference package."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fgo_integrity.mcap_io import read_mcap_summary
from fgo_integrity.synthetic_sim import run_synthetic_spoof_benchmark


def _check_wave1(repo_root: Path) -> dict[str, object]:
    """Check presence of Wave-1 raw dataset directories under ``data/raw/``."""
    raw_dir = repo_root / "data" / "raw"
    wave1_ids = [
        ("gvins_sports_field", "https://github.com/HKUST-Aerial-Robotics/GVINS-Dataset", "~3 GB"),
        ("urbannav_hk_medium", "https://github.com/IPNL-POLYU/UrbanNavDataset", "~7 GB"),
    ]
    statuses: dict[str, dict[str, object]] = {}
    all_present = True
    for ds_id, url, size in wave1_ids:
        ds_path = raw_dir / ds_id
        files = [p for p in ds_path.rglob("*") if p.is_file()] if ds_path.is_dir() else []
        present = len(files) > 0
        all_present = all_present and present
        statuses[ds_id] = {
            "path": str(ds_path),
            "present": present,
            "file_count": len(files),
            "approx_size": size,
            "url": url,
        }
    return {"all_present": all_present, "datasets": statuses}


def main() -> None:
    """Run CLI subcommands."""
    parser = argparse.ArgumentParser(prog="fgo-integrity")
    sub = parser.add_subparsers(dest="cmd", required=True)

    smoke = sub.add_parser("smoke", help="Run synthetic 3D spoofing smoke benchmark.")
    smoke.add_argument("--seed", type=int, default=42)

    mcap_info = sub.add_parser("mcap-info", help="Inspect and validate an MCAP v0 bag.")
    mcap_info.add_argument("bag", type=Path)

    wave1 = sub.add_parser("check-wave1", help="Check if Wave-1 raw datasets are downloaded.")
    wave1.add_argument("--repo-root", type=Path, default=Path.cwd())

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
    elif args.cmd == "mcap-info":
        info = read_mcap_summary(args.bag)
        print(json.dumps(asdict(info), indent=2))
    elif args.cmd == "check-wave1":
        print(json.dumps(_check_wave1(args.repo_root), indent=2))


if __name__ == "__main__":
    main()
