#!/usr/bin/env python3
"""Evaluate Tokyo Shinjuku, held-out Whampoa (I6), and Data20190428 LiDAR runs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from fgo_integrity.benchmark import evaluate_single_run, load_run_series

ROOT = Path(__file__).resolve().parents[1]
M09_DIR = ROOT / "runs" / "m09_extra"
SHINJUKU_GT = ROOT / "data" / "mcap" / "urbannav_tk_shinjuku" / "gt_enu.tum"
WHAMPOA_GT = ROOT / "data" / "mcap" / "urbannav_hk_deep_whampoa" / "gt_enu.tum"
VELO_GT = ROOT / "data" / "mcap" / "urbannav_hk_20190428" / "gt_enu.tum"

VARIANTS = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
WHAMPOA_ATK_S = (300.0, 500.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _log_finished(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    return "wrote" in log_path.read_text(encoding="utf-8", errors="replace")


def _eval_one(
    stem: Path,
    gt_tum: Path,
    *,
    tier: str,
    scenario: str,
    variant: str,
    seed: int = 0,
    atk_s: tuple[float, float] | None = None,
    max_dt_s: float = 0.10,
) -> dict[str, Any]:
    log_path = stem.with_suffix(".log")
    jsonl_path = stem.with_suffix(".jsonl")
    if not _log_finished(log_path) or not jsonl_path.exists():
        tail = (
            log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            if log_path.exists()
            else []
        )
        return {
            "tier": tier,
            "scenario": scenario,
            "variant": variant,
            "seed": seed,
            "status": "crashed_or_incomplete",
            "log_tail": tail[0] if tail else "",
        }
    series = load_run_series(jsonl_path, gt_tum, max_dt_s=max_dt_s)
    row = evaluate_single_run(
        series,
        scenario=scenario,
        tier=tier,
        seed=seed,
        attack_start_s=atk_s[0] if atk_s else None,
        attack_end_s=atk_s[1] if atk_s else None,
        val_window=(0.0, 1e9),
    )
    row["status"] = "ok"
    return row


def _print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'scenario':26s} {'variant':10s} {'n':>5s} {'H-RMSE':>8s} {'H-med':>7s} "
        f"{'V-RMSE':>8s} {'HPLmed':>7s} {'CovH':>6s} {'Av15':>6s} {'HMI15':>5s} "
        f"{'Av3':>5s} {'HMI3':>5s} {'inv':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.get("status") != "ok":
            print(
                f"{r['scenario']:26s} {r['variant']:10s}   STATUS={r.get('status')} "
                f"{r.get('log_tail', '')[:50]}"
            )
            continue
        hpl = f"{r['med_hpl_m']:7.2f}" if r.get("med_hpl_m") is not None else "      -"
        cov = f"{100.0 * r['cov_h_full']:5.1f}%" if r.get("cov_h_full") is not None else "     -"
        av15 = f"{100.0 * r['st_u_avail']:5.1f}%" if r.get("st_u_avail") is not None else "     -"
        hmi15 = f"{r['st_u_hmi']:5d}" if r.get("st_u_hmi") is not None else "    -"
        av3 = f"{100.0 * r['st_t_avail']:4.1f}%" if r.get("st_t_avail") is not None else "    -"
        hmi3 = f"{r['st_t_hmi']:5d}" if r.get("st_t_hmi") is not None else "    -"
        print(
            f"{r['scenario']:26s} {r['variant']:10s} {r['n_epochs']:5d} "
            f"{r['ate_h_rmse_m']:8.2f} {r['ate_h_median_m']:7.2f} {r['ate_v_rmse_m']:8.2f} "
            f"{hpl} {cov} {av15} {hmi15} {av3} {hmi3} {r['invariants_passed']!s:>5s}"
        )


def _inv_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    return {
        "n_ok": len(ok),
        "n_total": len(rows),
        "all_ok_invariants_passed": all(r["invariants_passed"] for r in ok),
        "total_i3": int(sum(r["i3_violations"] for r in ok)),
        "total_i4": int(sum(r["i4_violations"] for r in ok)),
        "total_i5": int(sum(r["i5_violations"] for r in ok)),
        "total_nan": int(sum(r["nan_count"] for r in ok)),
    }


def main() -> int:
    # 1. Tokyo Shinjuku
    sh_dir = M09_DIR / "tokyo_shinjuku"
    if sh_dir.exists():
        sh_rows = [
            _eval_one(
                sh_dir / f"shinjuku__{v}",
                SHINJUKU_GT,
                tier="tokyo_shinjuku_zeroshot",
                scenario="zero_attack_gnss_only",
                variant=v,
            )
            for v in VARIANTS
        ]
        sh_sum = {
            "dataset": "UrbanNav-TK Shinjuku (GNSS-only, --use-imu 0)",
            "geofence_role": "cross_city_zeroshot_I6",
            "frozen_model": "artifacts/models/uncert_ublox_mit.onnx",
            "frozen_conformal_s_h_s_v": [1.325901, 1.774577],
            **_inv_totals(sh_rows),
            "runs": sh_rows,
        }
        (M09_DIR / "tokyo_shinjuku_summary.json").write_text(
            json.dumps(sh_sum, indent=2) + "\n", encoding="utf-8"
        )
        _print_table("Tokyo Shinjuku Zero-Shot (--use-imu 0)", sh_rows)

    # 2. Held-out Whampoa Deep-Urban-1
    wh_dir = M09_DIR / "whampoa" / "runs"
    if wh_dir.exists():
        a_j, b_j = (
            wh_dir / "zero_attack__m3_hybrid.jsonl",
            wh_dir / "zero_attack__m3_hybrid__repeat.jsonl",
        )
        a_t, b_t = (
            wh_dir / "zero_attack__m3_hybrid.tum",
            wh_dir / "zero_attack__m3_hybrid__repeat.tum",
        )
        i8: dict[str, Any] = {"present": all(p.exists() for p in (a_j, b_j, a_t, b_t))}
        if i8["present"]:
            i8["jsonl_sha_a"], i8["jsonl_sha_b"] = _sha256(a_j), _sha256(b_j)
            i8["tum_sha_a"], i8["tum_sha_b"] = _sha256(a_t), _sha256(b_t)
            i8["jsonl_match"] = i8["jsonl_sha_a"] == i8["jsonl_sha_b"]
            i8["tum_match"] = i8["tum_sha_a"] == i8["tum_sha_b"]

        wh_rows = []
        for sc, atk, seed in (
            ("zero_attack", None, 0),
            ("jt25_broadband_ramp", WHAMPOA_ATK_S, 42),
        ):
            for v in VARIANTS:
                wh_rows.append(
                    _eval_one(
                        wh_dir / f"{sc}__{v}",
                        WHAMPOA_GT,
                        tier="whampoa_ood",
                        scenario=sc,
                        variant=v,
                        seed=seed,
                        atk_s=atk,
                    )
                )
        wh_sum = {
            "dataset": "UrbanNav-HK Deep-Urban-1 (Whampoa)",
            "geofence_role": "held_out_test_I6",
            "min_geofence_dist_m": 704.04,
            "origin_geofence_dist_m": 1160.06,
            "median_geofence_dist_m": 1273.97,
            "attack_window_trace_rel_s": list(WHAMPOA_ATK_S),
            "frozen_model": "artifacts/models/uncert_ublox_mit.onnx",
            "frozen_conformal_s_h_s_v": [1.325901, 1.774577],
            "i8_repeatability": i8,
            **_inv_totals(wh_rows),
            "runs": wh_rows,
        }
        (M09_DIR / "whampoa_summary.json").write_text(
            json.dumps(wh_sum, indent=2) + "\n", encoding="utf-8"
        )
        _print_table("Held-Out Whampoa Deep-Urban-1 (I6, zero retraining)", wh_rows)
        print(f"I8 repeatability: {i8}")

    # 3. Data20190428 real Velodyne HDL-32E ablation (if present)
    vl_dir = M09_DIR / "velodyne_20190428"
    if vl_dir.exists() and list(vl_dir.glob("*.jsonl")):
        specs = [("gnss_only", v) for v in VARIANTS] + [
            ("real_lidar", "m3_hybrid"),
            ("real_lidar_degen_gated", "m3_hybrid"),
            ("real_lidar_degen_ungated", "m3_hybrid"),
        ]
        vl_rows = [
            _eval_one(
                vl_dir / f"{sc}__{v}",
                VELO_GT,
                tier="velodyne_20190428",
                scenario=sc,
                variant=v,
                max_dt_s=0.15,
            )
            for sc, v in specs
        ]
        vl_sum = {
            "dataset": "UrbanNav-HK Data20190428 (Real Velodyne HDL-32E ICP)",
            "frozen_model": "artifacts/models/uncert_ublox_mit.onnx",
            "frozen_conformal_s_h_s_v": [1.325901, 1.774577],
            **_inv_totals(vl_rows),
            "runs": vl_rows,
        }
        (M09_DIR / "velodyne_20190428_summary.json").write_text(
            json.dumps(vl_sum, indent=2) + "\n", encoding="utf-8"
        )
        _print_table("Data20190428 Real Velodyne HDL-32E Ablation", vl_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
