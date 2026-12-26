#!/usr/bin/env python3
"""Check whether Wave-1 raw datasets are present under data/raw/ (no auto-downloads)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Wave-1 dataset presence locally.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    registry_path = args.repo_root / "data" / "DATASETS.yaml"
    registry: dict[str, Any] = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    raw_dir = args.repo_root / str(registry.get("local_raw_dir", "data/raw"))

    wave1 = [ds for ds in registry.get("datasets", []) if ds.get("wave") == 1]
    missing: list[dict[str, Any]] = []
    print(f"Checking Wave-1 datasets under {raw_dir}:")
    for ds in wave1:
        ds_id = str(ds["id"])
        ds_dir = raw_dir / ds_id
        files = [p for p in ds_dir.rglob("*") if p.is_file()] if ds_dir.is_dir() else []
        if files:
            print(f"  [OK]      {ds_id} ({len(files)} files)")
        else:
            print(f"  [MISSING] {ds_id} (~{ds.get('approx_size_gb', '?')} GB) -> {ds['url']}")
            missing.append(ds)

    if missing:
        print("\nWave-1 data not yet downloaded (M01.1 is blocked-data).")
        print("Place downloaded files manually under:")
        for ds in missing:
            print(f"  - {raw_dir / str(ds['id'])}/  ({ds['url']})")
        print("No automatic downloads are performed by this repository (Invariant I6).")
    else:
        print("\nAll Wave-1 datasets present! Ready to run rinex2mcap/gvins2mcap/gt2tum.")


if __name__ == "__main__":
    main()
