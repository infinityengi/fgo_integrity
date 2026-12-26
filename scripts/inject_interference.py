#!/usr/bin/env python3
"""CLI wrapper to apply YAML-driven observable-level interference to m02_trace.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fgo_integrity.interference import InterferenceInjector, load_interference_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply deterministic observable-level GNSS interference to an m02_trace.csv file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input clean m02_trace.csv path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML interference scenario configuration path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output perturbed m02_trace.csv path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed override (defaults to config.seed).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write JSON injection summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_interference_config(args.config)
    injector = InterferenceInjector(config, seed=args.seed)
    summary = injector.inject_trace_csv(args.input, args.output)
    payload = summary.to_dict()

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
