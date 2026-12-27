#!/usr/bin/env python3
"""Evaluate held-out Mong Kok (I6) and Tokyo Odaiba zero-shot M08 runs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from fgo_integrity.benchmark import (
    evaluate_single_run,
    load_run_series,
)

ROOT = Path(__file__).resolve().parents[1]
M08_DIR = ROOT / "runs" / "m08_verified"
MK_GT = ROOT / "data" / "mcap" / "urbannav_hk_harsh_mongkok" / "gt_enu.tum"
TK_GT = ROOT / "data" / "mcap" / "urbannav_tk_odaiba" / "gt_enu.tum"

VARIANTS = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
MK_SCENARIOS = (
    "zero_attack",
    "broadband_jam",
    "gradual_pulloff",
    "jt25_broadband_ramp",
    "jt25_meaconing_pulloff",
)
# load_run_series defines t_rel relative to JSONL t[0] (trace start),
# so MK_ATK_TRACE_S = (650.0, 850.0) maps directly to t_rel.
MK_ATK_TRACE_S = (650.0, 850.0)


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
    seed: int = 42,
    atk_s: tuple[float, float] | None = None,
    val_window: tuple[float, float] = (0.0, 1e9),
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
    series = load_run_series(jsonl_path, gt_tum, max_dt_s=0.10)
    row = evaluate_single_run(
        series,
        scenario=scenario,
        tier=tier,
        seed=seed,
        attack_start_s=atk_s[0] if atk_s else None,
        attack_end_s=atk_s[1] if atk_s else None,
        val_window=val_window,
    )
    row["status"] = "ok"
    return row


def _print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'scenario':24s} {'variant':10s} {'n':>5s} {'H-RMSE':>8s} {'H-med':>7s} "
        f"{'V-RMSE':>8s} {'HPLmed':>7s} {'CovH':>6s} {'Av15':>6s} {'HMI15':>5s} "
        f"{'Av3':>5s} {'HMI3':>5s} {'inv':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.get("status") != "ok":
            print(
                f"{r['scenario']:24s} {r['variant']:10s}   STATUS={r.get('status')} "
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
            f"{r['scenario']:24s} {r['variant']:10s} {r['n_epochs']:5d} "
            f"{r['ate_h_rmse_m']:8.2f} {r['ate_h_median_m']:7.2f} {r['ate_v_rmse_m']:8.2f} "
            f"{hpl} {cov} {av15} {hmi15} {av3} {hmi3} {r['invariants_passed']!s:>5s}"
        )


def main() -> int:
    mk_dir = M08_DIR / "mongkok" / "runs"
    tk_dir = M08_DIR / "tokyo_odaiba"

    # load_run_series measures t_rel from JSONL t[0] (trace start).
    mk_atk_rel = MK_ATK_TRACE_S

    # Check I8 bit-exact repeatability on Mong Kok clean M3_hybrid
    a_j = mk_dir / "zero_attack__m3_hybrid.jsonl"
    b_j = mk_dir / "zero_attack__m3_hybrid__repeat.jsonl"
    a_t = mk_dir / "zero_attack__m3_hybrid.tum"
    b_t = mk_dir / "zero_attack__m3_hybrid__repeat.tum"
    i8_check: dict[str, Any] = {"present": all(p.exists() for p in (a_j, b_j, a_t, b_t))}
    if i8_check["present"]:
        i8_check["jsonl_sha_a"] = _sha256(a_j)
        i8_check["jsonl_sha_b"] = _sha256(b_j)
        i8_check["tum_sha_a"] = _sha256(a_t)
        i8_check["tum_sha_b"] = _sha256(b_t)
        i8_check["jsonl_match"] = i8_check["jsonl_sha_a"] == i8_check["jsonl_sha_b"]
        i8_check["tum_match"] = i8_check["tum_sha_a"] == i8_check["tum_sha_b"]

    mk_rows: list[dict[str, Any]] = []
    for sc in MK_SCENARIOS:
        atk = None if sc == "zero_attack" else mk_atk_rel
        for v in VARIANTS:
            mk_rows.append(
                _eval_one(
                    mk_dir / f"{sc}__{v}",
                    MK_GT,
                    tier="mongkok_ood",
                    scenario=sc,
                    variant=v,
                    seed=0 if sc == "zero_attack" else 42,
                    atk_s=atk,
                )
            )

    tk_rows: list[dict[str, Any]] = []
    for v in VARIANTS:
        tk_rows.append(
            _eval_one(
                tk_dir / f"odaiba__{v}",
                TK_GT,
                tier="tokyo_odaiba_zeroshot",
                scenario="zero_attack_gnss_only",
                variant=v,
                seed=0,
                atk_s=None,
            )
        )

    # Compute exact I8/INV summary
    mk_ok = [r for r in mk_rows if r.get("status") == "ok"]
    mk_summary = {
        "dataset": "UrbanNav-HK Harsh-Urban-1 (Mong Kok)",
        "geofence_role": "held_out_test_I6",
        "min_geofence_dist_m": 1610.18,
        "attack_window_trace_rel_s": list(MK_ATK_TRACE_S),
        "attack_window_t_rel_s": list(mk_atk_rel),
        "frozen_model": "artifacts/models/uncert_ublox_mit.onnx",
        "frozen_conformal_s_h_s_v": [1.325901, 1.774577],
        "i8_repeatability": i8_check,
        "all_ok_invariants_passed": all(r["invariants_passed"] for r in mk_ok),
        "total_i3": int(sum(r["i3_violations"] for r in mk_ok)),
        "total_i4": int(sum(r["i4_violations"] for r in mk_ok)),
        "total_i5": int(sum(r["i5_violations"] for r in mk_ok)),
        "total_nan": int(sum(r["nan_count"] for r in mk_ok)),
        "runs": mk_rows,
    }
    tk_ok = [r for r in tk_rows if r.get("status") == "ok"]
    tk_summary = {
        "dataset": "UrbanNav-TK Odaiba (GNSS-only, --use-imu 0)",
        "geofence_role": "cross_city_zeroshot_I6",
        "frozen_model": "artifacts/models/uncert_ublox_mit.onnx",
        "frozen_conformal_s_h_s_v": [1.325901, 1.774577],
        "all_ok_invariants_passed": all(r["invariants_passed"] for r in tk_ok),
        "runs": tk_rows,
    }

    (M08_DIR / "mongkok_summary.json").write_text(
        json.dumps(mk_summary, indent=2) + "\n", encoding="utf-8"
    )
    (M08_DIR / "tokyo_odaiba_summary.json").write_text(
        json.dumps(tk_summary, indent=2) + "\n", encoding="utf-8"
    )

    _print_table("Held-Out Mong Kok (I6, zero retraining)", mk_rows)
    print(f"I8 repeatability: {i8_check}")
    print(
        f"Mong Kok ok={len(mk_ok)}/{len(mk_rows)} "
        f"I3={mk_summary['total_i3']} I4={mk_summary['total_i4']} "
        f"I5={mk_summary['total_i5']} NaN={mk_summary['total_nan']}"
    )
    _print_table("Tokyo Odaiba Zero-Shot (--use-imu 0)", tk_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
