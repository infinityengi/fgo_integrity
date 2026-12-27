#!/usr/bin/env python3
"""Export real UrbanNav-HK M06 replay to Rerun (.rrd) or pure-JSON 3D bundle.

When ``rerun-sdk`` is installed, writes a real 3D ``.rrd`` recording containing
ENU trajectories, live HPL/VPL bounding rings, error/PL scalar series, and
satellite LOS rays. Without ``rerun-sdk``, always supports exporting a clean
structured JSON replay bundle (``--export-json-bundle``) with zero external
SDK dependency (D14).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from fgo_integrity.benchmark import EpochSeries, load_run_series

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
VARIANT_RGB = {
    "m0_l2": [213, 94, 0],
    "m1_robust": [230, 159, 0],
    "m2_araim": [0, 114, 178],
    "m3_hybrid": [0, 158, 115],
}


def load_skyplot_by_epoch(trace_csv: Path) -> dict[int, list[dict[str, float | int | bool]]]:
    """Parse per-epoch satellite elevation/azimuth/C/N0 from ``m02_trace.csv``."""
    by_ts: dict[str, list[dict[str, float | int | bool]]] = {}
    ts_order: list[str] = []
    with trace_csv.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("OBS,"):
                continue
            cols = line.rstrip("\r\n").split(",")
            if len(cols) < 23:
                continue
            ts_str = cols[1]
            if ts_str not in by_ts:
                by_ts[ts_str] = []
                ts_order.append(ts_str)
            by_ts[ts_str].append(
                {
                    "sys": int(cols[2]),
                    "prn": int(cols[3]),
                    "cn0_dbhz": round(float(cols[19]), 2),
                    "el_rad": round(float(cols[20]), 5),
                    "az_rad": round(float(cols[21]), 5),
                    "excluded": cols[22].strip() in {"1", "true"},
                }
            )
    return {idx: by_ts[ts] for idx, ts in enumerate(ts_order)}


def _build_hpl_ring_points(
    center_enu: np.ndarray,
    radius_m: float,
    n_pts: int = 36,
) -> list[list[float]]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    cx, cy, cz = float(center_enu[0]), float(center_enu[1]), float(center_enu[2])
    r = max(0.0, float(radius_m))
    return [
        [round(cx + r * math.cos(float(a)), 3), round(cy + r * math.sin(float(a)), 3), round(cz, 3)]
        for a in ang
    ]


def _sat_los_unit_enu(el_rad: float, az_rad: float) -> list[float]:
    cos_el = math.cos(el_rad)
    # Navigation azimuth clockwise from North -> ENU (E, N, U)
    return [
        round(cos_el * math.sin(az_rad), 4),
        round(cos_el * math.cos(az_rad), 4),
        round(math.sin(el_rad), 4),
    ]


def build_replay_bundle(
    bench_dir: Path,
    gt_tum: Path,
    trace_csv: Path,
    *,
    tier: str = "tier1",
    scenario: str = "gradual_pulloff",
    seed: int = 42,
    attack_start_s: float = 150.0,
    attack_end_s: float = 350.0,
) -> dict[str, Any]:
    """Assemble a clean JSON replay bundle of trajectories, PLs, and skyplot rays."""
    runs_dir = bench_dir / "runs"
    series_map: dict[str, EpochSeries] = {}
    for v in VARIANTS:
        jsonl = runs_dir / f"{tier}__{scenario}__s{seed:02d}__{v}.jsonl"
        if jsonl.exists():
            series_map[v] = load_run_series(jsonl, gt_tum)
    if not series_map:
        raise FileNotFoundError(
            f"No matching JSONL runs found in {runs_dir} for {tier}/{scenario}/s{seed:02d}."
        )

    ref_key = "m3_hybrid" if "m3_hybrid" in series_map else next(iter(series_map))
    ref = series_map[ref_key]
    sky_by_ep = load_skyplot_by_epoch(trace_csv) if trace_csv.exists() else {}

    # Pick highest-elevation satellite present at attack start as nominal spoofed target label.
    target_sat: list[int] | None = None
    atk_idx_candidates = np.where(ref.t_rel >= attack_start_s)[0]
    if atk_idx_candidates.size > 0:
        ep0 = int(atk_idx_candidates[0])
        cands = [s for s in sky_by_ep.get(ep0, []) if not bool(s["excluded"])]
        if cands:
            best = max(cands, key=lambda s: float(s["el_rad"]))
            target_sat = [int(best["sys"]), int(best["prn"])]

    trajectories: dict[str, Any] = {
        "ground_truth": {
            "t_rel_s": [round(float(x), 3) for x in ref.t_rel],
            "pos_enu_m": [[round(float(c), 3) for c in row] for row in ref.gt_pos],
            "rgb": [15, 23, 42],
        }
    }
    for v, s in series_map.items():
        trajectories[v] = {
            "t_rel_s": [round(float(x), 3) for x in s.t_rel],
            "pos_enu_m": [[round(float(c), 3) for c in row] for row in s.est_pos],
            "err_h_m": [round(float(x), 3) for x in s.err_h],
            "err_v_m": [round(float(x), 3) for x in s.err_v],
            "hpl_m": [round(float(x), 3) for x in s.hpl],
            "vpl_m": [round(float(x), 3) for x in s.vpl],
            "alert": [bool(x) for x in s.alert],
            "num_excluded_fde": [int(x) for x in s.num_excluded_fde],
            "num_pr": [int(x) for x in s.num_pr],
            "rgb": VARIANT_RGB[v],
        }

    # Subsample 3D rings + LOS skyplot rays every 5 epochs to keep bundle compact.
    frames: list[dict[str, Any]] = []
    for i in range(0, ref.t_rel.size, 5):
        sats = []
        for sat in sky_by_ep.get(i, []):
            sats.append(
                {
                    **sat,
                    "los_enu": _sat_los_unit_enu(float(sat["el_rad"]), float(sat["az_rad"])),
                }
            )
        frames.append(
            {
                "epoch": int(i),
                "t_rel_s": round(float(ref.t_rel[i]), 3),
                "in_attack": bool(attack_start_s <= float(ref.t_rel[i]) <= attack_end_s),
                "hpl_ring_m3_enu": _build_hpl_ring_points(ref.est_pos[i], float(ref.hpl[i])),
                "hpl_m3_m": round(float(ref.hpl[i]), 3),
                "vpl_m3_m": round(float(ref.vpl[i]), 3),
                "sats": sats,
            }
        )

    return {
        "schema": "fgo_integrity_rerun_bundle_v1",
        "dataset": "UrbanNav-HK Medium-Urban-1 (Tsim Sha Tsui)",
        "tier": tier,
        "scenario": scenario,
        "seed": int(seed),
        "attack_window_t_rel_s": [float(attack_start_s), float(attack_end_s)],
        "target_sat_sys_prn": target_sat,
        "n_epochs": int(ref.t_rel.size),
        "variants": list(series_map.keys()),
        "trajectories": trajectories,
        "frames_step5": frames,
    }


def write_rrd_recording(bundle: dict[str, Any], out_rrd: Path) -> None:
    """Write a native Rerun ``.rrd`` file using ``rerun-sdk`` if installed."""
    rr = importlib.import_module("rerun")
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.init("fgo_integrity_urbannav", spawn=False)
    rr.save(str(out_rrd))

    gt = bundle["trajectories"]["ground_truth"]
    rr.log("world/gt_path", rr.LineStrips3D([gt["pos_enu_m"]], colors=[gt["rgb"]]), static=True)
    for v in bundle["variants"]:
        tr = bundle["trajectories"][v]
        rr.log(
            f"world/{v}/path", rr.LineStrips3D([tr["pos_enu_m"]], colors=[tr["rgb"]]), static=True
        )

    for fr in bundle["frames_step5"]:
        ep = int(fr["epoch"])
        rr.set_time_sequence("epoch", ep)
        rr.log("metrics/hpl_m3_m", rr.Scalar(float(fr["hpl_m3_m"])))
        rr.log("metrics/vpl_m3_m", rr.Scalar(float(fr["vpl_m3_m"])))
        color = [220, 38, 38] if fr["in_attack"] else [0, 158, 115]
        rr.log("world/m3_hybrid/hpl_ring", rr.LineStrips3D([fr["hpl_ring_m3_enu"]], colors=[color]))
        if fr["sats"]:
            origin = gt["pos_enu_m"][ep]
            rays = [
                [
                    origin,
                    [
                        origin[0] + 25.0 * s["los_enu"][0],
                        origin[1] + 25.0 * s["los_enu"][1],
                        origin[2] + 25.0 * s["los_enu"][2],
                    ],
                ]
                for s in fr["sats"]
            ]
            sat_cols = [[148, 163, 184] if s["excluded"] else [0, 114, 178] for s in fr["sats"]]
            rr.log("world/gnss_rays", rr.LineStrips3D(rays, colors=sat_cols))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UrbanNav-HK M06 replay for Rerun.")
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "runs" / "m06_bench")
    parser.add_argument(
        "--gt-tum",
        type=Path,
        default=ROOT / "data" / "mcap" / "urbannav_hk_medium" / "gt_enu.tum",
    )
    parser.add_argument(
        "--trace-csv",
        type=Path,
        default=ROOT / "data" / "mcap" / "urbannav_hk_medium" / "m02_trace.csv",
    )
    parser.add_argument("--tier", default="tier1")
    parser.add_argument("--scenario", default="gradual_pulloff")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attack-start-s", type=float, default=150.0)
    parser.add_argument("--attack-end-s", type=float, default=350.0)
    parser.add_argument("--export-json-bundle", type=Path, default=None)
    parser.add_argument("--out-rrd", type=Path, default=None)
    args = parser.parse_args()

    bundle = build_replay_bundle(
        args.bench_dir,
        args.gt_tum,
        args.trace_csv,
        tier=args.tier,
        scenario=args.scenario,
        seed=args.seed,
        attack_start_s=args.attack_start_s,
        attack_end_s=args.attack_end_s,
    )

    if args.export_json_bundle is not None:
        args.export_json_bundle.parent.mkdir(parents=True, exist_ok=True)
        args.export_json_bundle.write_text(json.dumps(bundle), encoding="utf-8")
        print(f"Wrote Rerun JSON replay bundle: {args.export_json_bundle}")

    if args.out_rrd is not None:
        try:
            write_rrd_recording(bundle, args.out_rrd)
            print(f"Wrote Rerun .rrd recording: {args.out_rrd}")
        except ModuleNotFoundError:
            print(
                "rerun-sdk is not installed in this environment. Install it with "
                "`pip install rerun-sdk` and re-run with --out-rrd, or consume the "
                "JSON bundle exported via --export-json-bundle (D14).",
                file=sys.stderr,
            )
            sys.exit(2)


if __name__ == "__main__":
    main()
