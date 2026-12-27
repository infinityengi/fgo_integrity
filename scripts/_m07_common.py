#!/usr/bin/env python3
"""Shared constants, data loading, and rendering helpers for M07 deliverables."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from fgo_integrity.benchmark import EpochSeries, load_run_series

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = ROOT / "fgo_integrity_style.mplstyle"

VARIANT_ORDER: tuple[str, ...] = ("m0_l2", "m1_robust", "m2_araim", "m3_hybrid")
VARIANT_LABELS: dict[str, str] = {
    "m0_l2": "M0_l2",
    "m1_robust": "M1_robust",
    "m2_araim": "M2_araim",
    "m3_hybrid": "M3_hybrid",
}
VARIANT_COLORS: dict[str, str] = {
    "m0_l2": "#D55E00",
    "m1_robust": "#E69F00",
    "m2_araim": "#0072B2",
    "m3_hybrid": "#009E73",
}
SCENARIO_SHORT: dict[str, str] = {
    "zero_attack": "clean",
    "broadband_jam": "bb_jam",
    "swept_jam": "swp_jam",
    "instant_jump": "jump",
    "gradual_pulloff": "pulloff",
    "clock_push": "clk_push",
    "jt25_broadband_ramp": "jt25_bb*",
    "jt25_meaconing_pulloff": "jt25_meac*",
}
TIER2_ORDER: tuple[str, ...] = (
    "broadband_jam",
    "swept_jam",
    "jt25_broadband_ramp",
    "gradual_pulloff",
)
ATTACK_WINDOW_S: tuple[float, float] = (150.0, 350.0)
AL_H_URBAN_M: float = 15.0
AL_H_TIGHT_M: float = 3.0


@dataclass(frozen=True)
class M07DataBundle:
    """Loaded M06 benchmark summaries and gradual-pulloff replay series."""

    tier1_rows: list[dict[str, Any]]
    tier2_rows: list[dict[str, Any]]
    tier3_rows: list[dict[str, Any]]
    roc_cal: dict[str, Any]
    manifest: dict[str, Any]
    pulloff_series: dict[str, EpochSeries]
    skyplot_by_epoch: dict[int, list[dict[str, float | int | bool]]]


def apply_style() -> None:
    """Apply the shared Okabe-Ito Matplotlib style sheet."""
    if STYLE_PATH.exists():
        plt.style.use(STYLE_PATH)


def load_json_optional(path: Path, default: Any) -> Any:
    """Load JSON if present, otherwise return ``default``."""
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_skyplot_by_epoch(trace_csv: Path) -> dict[int, list[dict[str, float | int | bool]]]:
    """Parse per-epoch satellite elevation, azimuth, and C/N0 from ``m02_trace.csv``."""
    if not trace_csv.exists():
        return {}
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
                    "cn0_dbhz": float(cols[19]),
                    "el_rad": float(cols[20]),
                    "az_rad": float(cols[21]),
                    "excluded": cols[22].strip() in {"1", "true"},
                }
            )
    return {idx: by_ts[ts] for idx, ts in enumerate(ts_order)}


def load_bench_bundle(
    bench_dir: Path,
    gt_tum: Path,
    trace_csv: Path,
    *,
    scenario: str = "gradual_pulloff",
    seed: int = 42,
) -> M07DataBundle:
    """Load M06 summary JSONs, replay series, and optional skyplot observations."""
    runs_dir = bench_dir / "runs"
    pulloff_series: dict[str, EpochSeries] = {}
    for v in VARIANT_ORDER:
        jsonl = runs_dir / f"tier1__{scenario}__s{seed:02d}__{v}.jsonl"
        if jsonl.exists() and gt_tum.exists():
            pulloff_series[v] = load_run_series(jsonl, gt_tum)
    if not pulloff_series:
        raise FileNotFoundError(
            f"No JSONL runs found in {runs_dir} for tier1/{scenario}/s{seed:02d}."
        )
    return M07DataBundle(
        tier1_rows=load_json_optional(bench_dir / "summary_tier1.json", []),
        tier2_rows=load_json_optional(bench_dir / "summary_tier2_20seed.json", []),
        tier3_rows=load_json_optional(bench_dir / "summary_tier3_failure_modes.json", []),
        roc_cal=load_json_optional(bench_dir / "roc_calibration.json", {}),
        manifest=load_json_optional(bench_dir / "manifest_i8.json", {}),
        pulloff_series=pulloff_series,
        skyplot_by_epoch=load_skyplot_by_epoch(trace_csv),
    )


def count_pdf_pages(pdf_path: Path) -> int:
    """Count PDF page objects without external PDF libraries."""
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b", raw))


def fig_to_rgb_array(fig: matplotlib.figure.Figure) -> NDArray[np.uint8]:
    """Render a Matplotlib figure canvas to a contiguous ``(H, W, 3)`` uint8 RGB array."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return np.ascontiguousarray(rgba[:, :, :3])
