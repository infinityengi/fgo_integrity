"""Online-faithful GNSS feature extraction, GT anchor clock estimation, and I6 geofencing.

Clean-room Apache-2.0 implementation of SPEC.md §5 and Invariant I6:
  - Per-epoch, per-constellation anchor-satellite GT clock offset estimation
    via weighted median + Huber IRLS on open-sky anchors (el > 35 deg, C/N0 > 40 dB-Hz)
    with deterministic fallback tiers and u-blox ±1 ms clock-jump handling.
  - Receiver-normalized C/N0_tilde = C/N0 - P95_open_sky(C/N0)_rx.
  - Strictly >= 500 m geographic geofence verification (Mong Kok locked in test).
  - Locked float32 online feature schema shared identically by Python training and
    C++ M3_hybrid inference.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]
from numpy.typing import NDArray

from fgo_integrity.clamping import elevation_sigma_floor
from fgo_integrity.geodesy import (
    C_LIGHT,
    OMEGA_E,
    ecef_to_lla,
    enu_to_ecef,
    lla_to_ecef,
    rot_enu_to_ecef,
    sagnac_rotate,
)

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]

FEATURE_SCHEMA_VERSION: str = "1.0"

FEATURE_NAMES: tuple[str, ...] = (
    "elevation_deg",
    "sin_el",
    "cn0_tilde_dbhz",
    "pr_prior_innov_m",
    "abs_pr_prior_innov_m",
    "doppler_prior_innov_mps",
    "abs_doppler_prior_innov_mps",
    "lock_count",
    "constellation_id",
    "n_sats_epoch",
)

FEATURE_UNITS: dict[str, str] = {
    "elevation_deg": "deg",
    "sin_el": "1",
    "cn0_tilde_dbhz": "dB-Hz",
    "pr_prior_innov_m": "m",
    "abs_pr_prior_innov_m": "m",
    "doppler_prior_innov_mps": "m/s",
    "abs_doppler_prior_innov_mps": "m/s",
    "lock_count": "epochs",
    "constellation_id": "1",
    "n_sats_epoch": "count",
}

FEATURE_CLIP_BOUNDS: dict[str, tuple[float, float]] = {
    "elevation_deg": (0.0, 90.0),
    "sin_el": (float(math.sin(math.radians(5.0))), 1.0),
    "cn0_tilde_dbhz": (-40.0, 20.0),
    "pr_prior_innov_m": (-200.0, 200.0),
    "abs_pr_prior_innov_m": (0.0, 200.0),
    "doppler_prior_innov_mps": (-50.0, 50.0),
    "abs_doppler_prior_innov_mps": (0.0, 50.0),
    "lock_count": (1.0, 60.0),
    "constellation_id": (0.0, 3.0),
    "n_sats_epoch": (1.0, 64.0),
}

REQUIRED_HELD_OUT_TEST_DATASETS: tuple[str, ...] = ("urbannav_hk_harsh_mongkok",)


@dataclass(frozen=True)
class AnchorClockResult:
    """Per-epoch, per-constellation GT receiver clock offset estimate."""

    clock_offset_m: float
    num_anchors: int
    tier: str
    residuals_m: FloatArray
    converged: bool


@dataclass(frozen=True)
class GeoBBox:
    """WGS-84 geodetic bounding box in degrees."""

    lat_min_deg: float
    lat_max_deg: float
    lon_min_deg: float
    lon_max_deg: float


@dataclass(frozen=True)
class GeofenceAuditResult:
    """Result of verifying Invariant I6 geofence and temporal-split separation."""

    passed: bool
    buffer_m: float
    min_distance_m: float
    violations: tuple[str, ...]
    pair_distances_m: dict[str, float]


@dataclass(frozen=True)
class ParsedTraceObs:
    """Single ``OBS`` row parsed from an M02 CSV trace."""

    sys: int
    prn: int
    signal: int
    pseudorange_m: float
    range_rate_mps: float | None
    sat_pos_ecef_m: FloatArray
    sat_vel_ecef_mps: FloatArray
    sat_clock_bias_m: float
    sat_clock_drift_mps: float
    iono_m: float
    tropo_m: float
    sigma_pr_m: float
    sigma_rr_mps: float
    cn0_dbhz: float
    elevation_rad: float
    azimuth_rad: float
    excluded: bool


@dataclass(frozen=True)
class ParsedTraceEpoch:
    """All GNSS observations belonging to one trace timestamp."""

    timestamp_s: float
    obs: tuple[ParsedTraceObs, ...]


@dataclass(frozen=True)
class ParsedTrace:
    """Parsed header metadata and chronological GNSS epochs from ``m02_trace.csv``."""

    origin_ecef_m: FloatArray
    lever_arm_body_m: FloatArray
    sat_frame: str
    init_time_s: float
    init_pos_enu_m: FloatArray
    init_vel_enu_mps: FloatArray
    init_quat_xyzw: FloatArray
    epochs: tuple[ParsedTraceEpoch, ...]


def weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Compute the deterministic weighted median of 1-D finite ``values``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if v.size == 0 or v.size != w.size:
        raise ValueError("values and weights must be non-empty arrays of equal length.")
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        finite_v = v[np.isfinite(v)]
        if finite_v.size == 0:
            return float("nan")
        return float(np.median(finite_v))
    v = v[mask]
    w = w[mask]
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    half = 0.5 * float(cum[-1])
    idx = int(np.searchsorted(cum, half, side="left"))
    idx = min(idx, v_s.size - 1)
    if idx + 1 < v_s.size and math.isclose(float(cum[idx]), half, rel_tol=1e-12, abs_tol=1e-15):
        return 0.5 * float(v_s[idx] + v_s[idx + 1])
    return float(v_s[idx])


def huber_location(
    values: FloatArray,
    weights: FloatArray,
    *,
    delta_m: float = 2.0,
    max_iter: int = 25,
    tol: float = 1e-9,
) -> tuple[float, bool]:
    """Compute deterministic weighted Huber M-estimate of location."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        return float("nan"), False
    v = v[mask]
    w = w[mask]
    if v.size == 1:
        return float(v[0]), True
    mu = weighted_median(v, w)
    delta = max(float(delta_m), 1e-6)
    converged = False
    for _ in range(max(1, max_iter)):
        r = v - mu
        abs_r = np.abs(r)
        psi_w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        eff_w = w * psi_w
        w_sum = float(np.sum(eff_w))
        if w_sum <= 0.0:
            break
        mu_new = float(np.sum(eff_w * v) / w_sum)
        if abs(mu_new - mu) <= tol:
            mu = mu_new
            converged = True
            break
        mu = mu_new
    return mu, converged


def estimate_anchor_clock_offset(
    y_m: FloatArray,
    el_rad: FloatArray,
    cn0_dbhz: FloatArray,
    *,
    anchor_el_deg: float = 35.0,
    anchor_cn0_dbhz: float = 40.0,
    relaxed_el_deg: float = 25.0,
    relaxed_cn0_dbhz: float = 32.0,
    huber_delta_m: float = 2.0,
    single_anchor_consistency_m: float = 10.0,
) -> AnchorClockResult:
    """Estimate per-epoch, per-constellation GT receiver clock offset (SPEC.md §5).

    Uses a deterministic fallback ladder:
      1. ``anchor_huber``: >= 2 strict open-sky anchors (el > 35 deg, C/N0 > 40 dB-Hz).
      2. ``single_anchor`` / ``relaxed_huber``: 1 strict anchor (cross-checked against
         relaxed open-sky satellites if >= 3 relaxed satellites exist).
      3. ``relaxed_huber``: relaxed open-sky satellites (el > 25 deg, C/N0 > 32 dB-Hz).
      4. ``all_sat_huber``: all finite active satellites in the constellation.
    """
    y = np.asarray(y_m, dtype=np.float64).reshape(-1)
    el = np.asarray(el_rad, dtype=np.float64).reshape(-1)
    cn0 = np.asarray(cn0_dbhz, dtype=np.float64).reshape(-1)
    if not (y.size == el.size == cn0.size):
        raise ValueError("y_m, el_rad, and cn0_dbhz must share the same length.")

    valid = np.isfinite(y) & np.isfinite(el) & np.isfinite(cn0)
    if not np.any(valid):
        return AnchorClockResult(
            clock_offset_m=float("nan"),
            num_anchors=0,
            tier="empty",
            residuals_m=np.full_like(y, float("nan")),
            converged=False,
        )

    el_deg = np.rad2deg(el)
    sin_el = np.sin(np.clip(el, math.radians(5.0), 0.5 * math.pi))
    weights = (sin_el**2) * (10.0 ** ((np.clip(cn0, 10.0, 60.0) - 40.0) / 20.0))

    strict_mask = valid & (el_deg > anchor_el_deg) & (cn0 > anchor_cn0_dbhz)
    relaxed_mask = valid & (el_deg > relaxed_el_deg) & (cn0 > relaxed_cn0_dbhz)
    n_strict = int(np.sum(strict_mask))

    if n_strict >= 2:
        clk, conv = huber_location(y[strict_mask], weights[strict_mask], delta_m=huber_delta_m)
        tier = "anchor_huber"
    elif n_strict == 1:
        y_single = float(y[strict_mask][0])
        if int(np.sum(relaxed_mask)) >= 3:
            med_rel = weighted_median(y[relaxed_mask], weights[relaxed_mask])
            if abs(y_single - med_rel) <= single_anchor_consistency_m:
                clk, conv, tier = y_single, True, "single_anchor"
            else:
                clk, conv = huber_location(
                    y[relaxed_mask], weights[relaxed_mask], delta_m=huber_delta_m
                )
                tier = "relaxed_huber"
        else:
            clk, conv, tier = y_single, True, "single_anchor"
    elif np.any(relaxed_mask):
        clk, conv = huber_location(y[relaxed_mask], weights[relaxed_mask], delta_m=huber_delta_m)
        tier = "relaxed_huber"
    else:
        clk, conv = huber_location(y[valid], weights[valid], delta_m=huber_delta_m)
        tier = "all_sat_huber"

    return AnchorClockResult(
        clock_offset_m=float(clk),
        num_anchors=n_strict,
        tier=tier,
        residuals_m=np.asarray(y - clk, dtype=np.float64),
        converged=bool(conv),
    )


def detect_clock_reset(
    prev_pr_by_sat: dict[tuple[int, int, int], float],
    curr_pr_by_sat: dict[tuple[int, int, int], float],
    *,
    threshold_m: float = 1.0e5,
) -> tuple[bool, float]:
    """Detect u-blox ±1 ms clock jump via median overlapping ΔPR (SPEC.md §2.4)."""
    deltas = [
        curr_pr - prev_pr_by_sat[key]
        for key, curr_pr in curr_pr_by_sat.items()
        if key in prev_pr_by_sat and math.isfinite(curr_pr) and math.isfinite(prev_pr_by_sat[key])
    ]
    if not deltas:
        return False, 0.0
    med = float(np.median(np.asarray(deltas, dtype=np.float64)))
    return abs(med) > threshold_m, med


def compute_open_sky_cn0_p95(
    cn0_dbhz: FloatArray,
    el_rad: FloatArray,
    *,
    min_el_deg: float = 35.0,
    fallback_dbhz: float = 45.0,
) -> float:
    """Compute receiver open-sky 95th percentile C/N0 for receiver normalization (SPEC.md §5)."""
    cn0 = np.asarray(cn0_dbhz, dtype=np.float64).reshape(-1)
    el_deg = np.rad2deg(np.asarray(el_rad, dtype=np.float64).reshape(-1))
    valid = np.isfinite(cn0) & np.isfinite(el_deg) & (cn0 > 0.0)
    open_sky = valid & (el_deg > min_el_deg)
    if np.any(open_sky):
        return float(np.percentile(cn0[open_sky], 95.0))
    if np.any(valid):
        return float(np.percentile(cn0[valid], 95.0))
    return float(fallback_dbhz)


def normalize_cn0(cn0_dbhz: FloatArray, p95_open_sky_dbhz: float) -> FloatArray:
    """Compute receiver-normalized ``C/N0_tilde = C/N0 - P95_open_sky(C/N0)_rx``."""
    return np.asarray(np.asarray(cn0_dbhz, dtype=np.float64) - float(p95_open_sky_dbhz))


def wgs84_distance_m(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    """Compute WGS-84 Euclidean ECEF distance [m] between two sea-level geodetic points."""
    p1 = lla_to_ecef(math.radians(lat1_deg), math.radians(lon1_deg), 0.0)
    p2 = lla_to_ecef(math.radians(lat2_deg), math.radians(lon2_deg), 0.0)
    return float(np.linalg.norm(p2 - p1))


def bbox_min_distance_m(box_a: GeoBBox, box_b: GeoBBox) -> float:
    """Compute exact minimum surface distance [m] between two WGS-84 bounding boxes."""
    lat_gap = max(
        0.0, max(box_a.lat_min_deg - box_b.lat_max_deg, box_b.lat_min_deg - box_a.lat_max_deg)
    )
    lon_gap = max(
        0.0, max(box_a.lon_min_deg - box_b.lon_max_deg, box_b.lon_min_deg - box_a.lon_max_deg)
    )
    if lat_gap == 0.0 and lon_gap == 0.0:
        return 0.0
    lat_a = (
        box_a.lat_min_deg
        if box_a.lat_min_deg > box_b.lat_max_deg
        else box_a.lat_max_deg
        if box_b.lat_min_deg > box_a.lat_max_deg
        else 0.5
        * (max(box_a.lat_min_deg, box_b.lat_min_deg) + min(box_a.lat_max_deg, box_b.lat_max_deg))
    )
    lat_b = (
        box_b.lat_max_deg
        if box_a.lat_min_deg > box_b.lat_max_deg
        else box_b.lat_min_deg
        if box_b.lat_min_deg > box_a.lat_max_deg
        else lat_a
    )
    lon_a = (
        box_a.lon_min_deg
        if box_a.lon_min_deg > box_b.lon_max_deg
        else box_a.lon_max_deg
        if box_b.lon_min_deg > box_a.lon_max_deg
        else 0.5
        * (max(box_a.lon_min_deg, box_b.lon_min_deg) + min(box_a.lon_max_deg, box_b.lon_max_deg))
    )
    lon_b = (
        box_b.lon_max_deg
        if box_a.lon_min_deg > box_b.lon_max_deg
        else box_b.lon_min_deg
        if box_b.lon_min_deg > box_a.lon_max_deg
        else lon_a
    )
    return wgs84_distance_m(lat_a, lon_a, lat_b, lon_b)


def point_to_bbox_min_distance_m(lat_deg: float, lon_deg: float, box: GeoBBox) -> float:
    """Compute minimum distance [m] from a geodetic point to a bounding box."""
    lat_c = min(max(lat_deg, box.lat_min_deg), box.lat_max_deg)
    lon_c = min(max(lon_deg, box.lon_min_deg), box.lon_max_deg)
    if lat_c == lat_deg and lon_c == lon_deg:
        return 0.0
    return wgs84_distance_m(lat_deg, lon_deg, lat_c, lon_c)


def _bbox_from_mapping(raw: dict[str, Any]) -> GeoBBox:
    return GeoBBox(
        lat_min_deg=float(raw["lat_min"]),
        lat_max_deg=float(raw["lat_max"]),
        lon_min_deg=float(raw["lon_min"]),
        lon_max_deg=float(raw["lon_max"]),
    )


def load_splits_config(path: str | Path) -> dict[str, Any]:
    """Load ``data/splits.yaml`` into a validated dictionary."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "datasets" not in raw:
        raise ValueError(f"Invalid splits YAML structure in {path}")
    return dict(raw)


def assign_temporal_split(t_rel_s: float, temporal_splits: dict[str, Any]) -> str:
    """Map relative epoch timestamp ``t_rel_s`` to ``train|cal|val|guard``."""
    for split_name in ("cal", "val", "train"):
        spec = temporal_splits.get(split_name)
        if not isinstance(spec, dict):
            continue
        t_start = float(spec["t_start_s"])
        t_end = float(spec["t_end_s"])
        if t_start <= t_rel_s <= t_end:
            return split_name
    return "guard"


def verify_geofence_splits(
    splits_cfg: dict[str, Any],
    *,
    sample_latlon_by_split: dict[str, FloatArray] | None = None,
    min_required_buffer_m: float = 500.0,
) -> GeofenceAuditResult:
    """Audit Invariant I6 geofence separation (>= 500 m) and temporal guards."""
    buffer_m = float(splits_cfg.get("geofence_buffer_m", min_required_buffer_m))
    violations: list[str] = []
    pair_distances: dict[str, float] = {}
    min_dist = math.inf

    if buffer_m < min_required_buffer_m:
        violations.append(
            f"geofence_buffer_m={buffer_m:.1f} m < required {min_required_buffer_m:.1f} m"
        )

    datasets = splits_cfg.get("datasets", {})
    if not isinstance(datasets, dict) or not datasets:
        return GeofenceAuditResult(
            passed=False,
            buffer_m=buffer_m,
            min_distance_m=0.0,
            violations=("Missing datasets mapping in splits config.",),
            pair_distances_m={},
        )

    for req_id in REQUIRED_HELD_OUT_TEST_DATASETS:
        entry = datasets.get(req_id)
        if not isinstance(entry, dict) or entry.get("split") != "test":
            violations.append(f"Required held-out dataset {req_id!r} must have split=='test'.")

    test_boxes: dict[str, GeoBBox] = {}
    dev_boxes: dict[str, GeoBBox] = {}
    for ds_id, entry in datasets.items():
        if not isinstance(entry, dict):
            continue
        bbox_raw = entry.get("bbox_deg")
        if not isinstance(bbox_raw, dict):
            violations.append(f"Dataset {ds_id!r} missing bbox_deg.")
            continue
        box = _bbox_from_mapping(bbox_raw)
        if entry.get("split") == "test":
            test_boxes[str(ds_id)] = box
        else:
            dev_boxes[str(ds_id)] = box

        temporal = entry.get("temporal_splits")
        if isinstance(temporal, dict):
            lag_s = float(entry.get("smoother_lag_window_s", 10.0))
            intervals: list[tuple[float, float, str]] = []
            for sname, sspec in temporal.items():
                if not isinstance(sspec, dict):
                    continue
                t0 = float(sspec["t_start_s"])
                t1 = float(sspec["t_end_s"])
                if t1 <= t0:
                    violations.append(f"{ds_id}.{sname} has invalid interval [{t0}, {t1}].")
                intervals.append((t0, t1, str(sname)))
            intervals.sort(key=lambda item: item[0])
            for (a0, a1, aname), (b0, _b1, bname) in itertools.pairwise(intervals):
                gap = b0 - a1
                if gap < lag_s:
                    violations.append(
                        f"{ds_id} temporal gap between {aname} [{a0},{a1}] and {bname} "
                        f"is {gap:.1f} s < smoother_lag_window_s={lag_s:.1f} s."
                    )

    for dev_id, dbox in dev_boxes.items():
        for test_id, tbox in test_boxes.items():
            dist = bbox_min_distance_m(dbox, tbox)
            key = f"{dev_id}__vs__{test_id}"
            pair_distances[key] = dist
            min_dist = min(min_dist, dist)
            if dist < buffer_m:
                violations.append(
                    f"Geofence violation ({key}): min distance {dist:.1f} m < {buffer_m:.1f} m."
                )

    if sample_latlon_by_split is not None:
        for split_name, latlon in sample_latlon_by_split.items():
            if split_name == "test":
                continue
            pts = np.asarray(latlon, dtype=np.float64)
            if pts.size == 0:
                continue
            if pts.ndim != 2 or pts.shape[1] != 2:
                raise ValueError(f"sample_latlon_by_split[{split_name!r}] must have shape (N, 2).")
            for test_id, tbox in test_boxes.items():
                dists = np.array(
                    [
                        point_to_bbox_min_distance_m(float(lat), float(lon), tbox)
                        for lat, lon in pts
                    ],
                    dtype=np.float64,
                )
                d_min = float(np.min(dists))
                key = f"samples:{split_name}__vs__{test_id}"
                pair_distances[key] = d_min
                min_dist = min(min_dist, d_min)
                if d_min < buffer_m:
                    violations.append(
                        f"Sample geofence violation ({key}): min distance {d_min:.1f} m < "
                        f"{buffer_m:.1f} m."
                    )

    if not math.isfinite(min_dist):
        min_dist = 0.0
    return GeofenceAuditResult(
        passed=(len(violations) == 0),
        buffer_m=buffer_m,
        min_distance_m=min_dist,
        violations=tuple(violations),
        pair_distances_m=pair_distances,
    )


def parse_m02_trace_csv(path: str | Path) -> ParsedTrace:
    """Parse an M02 CSV trace into header metadata and chronological GNSS epochs."""
    origin = np.zeros(3, dtype=np.float64)
    lever = np.zeros(3, dtype=np.float64)
    sat_frame = "tx"
    init_time_s = 0.0
    init_pos = np.zeros(3, dtype=np.float64)
    init_vel = np.zeros(3, dtype=np.float64)
    init_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    has_origin = False
    has_init = False

    epochs_map: dict[float, list[ParsedTraceObs]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            cols = [c.strip() for c in line.split(",")]
            tag = cols[0]
            if tag == "ORIGIN" and len(cols) >= 4:
                origin = np.array(
                    [float(cols[1]), float(cols[2]), float(cols[3])], dtype=np.float64
                )
                has_origin = True
            elif tag == "LEVER" and len(cols) >= 4:
                lever = np.array([float(cols[1]), float(cols[2]), float(cols[3])], dtype=np.float64)
            elif tag == "SAT_FRAME" and len(cols) >= 2:
                sat_frame = cols[1].lower()
            elif tag == "INIT" and len(cols) >= 12:
                init_time_s = float(cols[1])
                init_pos = np.array(
                    [float(cols[2]), float(cols[3]), float(cols[4])], dtype=np.float64
                )
                init_vel = np.array(
                    [float(cols[5]), float(cols[6]), float(cols[7])], dtype=np.float64
                )
                q = np.array(
                    [float(cols[8]), float(cols[9]), float(cols[10]), float(cols[11])],
                    dtype=np.float64,
                )
                nrm = float(np.linalg.norm(q))
                init_quat = q / nrm if nrm > 1e-8 else init_quat
                has_init = True
            elif tag == "OBS" and len(cols) >= 23:
                t_s = float(cols[1])
                rr_val: float | None = None
                if cols[6]:
                    rr_f = float(cols[6])
                    if math.isfinite(rr_f):
                        rr_val = rr_f
                obs = ParsedTraceObs(
                    sys=int(cols[2]),
                    prn=int(cols[3]),
                    signal=int(cols[4]),
                    pseudorange_m=float(cols[5]),
                    range_rate_mps=rr_val,
                    sat_pos_ecef_m=np.array(
                        [float(cols[7]), float(cols[8]), float(cols[9])], dtype=np.float64
                    ),
                    sat_vel_ecef_mps=np.array(
                        [float(cols[10]), float(cols[11]), float(cols[12])], dtype=np.float64
                    ),
                    sat_clock_bias_m=float(cols[13]),
                    sat_clock_drift_mps=float(cols[14]),
                    iono_m=float(cols[15]),
                    tropo_m=float(cols[16]),
                    sigma_pr_m=float(cols[17]),
                    sigma_rr_mps=float(cols[18]),
                    cn0_dbhz=float(cols[19]),
                    elevation_rad=float(cols[20]),
                    azimuth_rad=float(cols[21]),
                    excluded=(cols[22] in {"1", "true"}),
                )
                epochs_map.setdefault(t_s, []).append(obs)

    if not has_origin:
        raise ValueError(f"Missing ORIGIN header in trace CSV: {path}")
    if not epochs_map:
        raise ValueError(f"No OBS rows found in trace CSV: {path}")

    ts_sorted = sorted(epochs_map.keys())
    if not has_init:
        init_time_s = ts_sorted[0]
    epochs = tuple(ParsedTraceEpoch(timestamp_s=t, obs=tuple(epochs_map[t])) for t in ts_sorted)
    return ParsedTrace(
        origin_ecef_m=origin,
        lever_arm_body_m=lever,
        sat_frame=sat_frame,
        init_time_s=init_time_s,
        init_pos_enu_m=init_pos,
        init_vel_enu_mps=init_vel,
        init_quat_xyzw=init_quat,
        epochs=epochs,
    )


def _quat_xyzw_to_rot(q_xyzw: FloatArray) -> FloatArray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _sagnac_sat_pos(obs: ParsedTraceObs, rx_ecef_m: FloatArray, sat_frame: str) -> FloatArray:
    if sat_frame == "sagnac":
        return obs.sat_pos_ecef_m
    tau = float(np.linalg.norm(obs.sat_pos_ecef_m - rx_ecef_m)) / C_LIGHT
    return sagnac_rotate(obs.sat_pos_ecef_m, tau)


def _sagnac_range_rate_mps(
    sat_pos: FloatArray, sat_vel: FloatArray, rx_pos: FloatArray, rx_vel: FloatArray
) -> float:
    return float(
        (OMEGA_E / C_LIGHT)
        * (
            sat_vel[0] * rx_pos[1]
            + sat_pos[0] * rx_vel[1]
            - sat_vel[1] * rx_pos[0]
            - sat_pos[1] * rx_vel[0]
        )
    )


def _causal_wls_update(
    active_obs: list[ParsedTraceObs],
    p_prior_ecef: FloatArray,
    v_prior_ecef: FloatArray,
    sat_frame: str,
) -> tuple[FloatArray, FloatArray]:
    """Lightweight damped Huber-WLS SPP update purely from online observables (zero GT)."""
    p = p_prior_ecef.copy()
    v = v_prior_ecef.copy()
    systems = sorted({o.sys for o in active_obs})
    if len(active_obs) >= 3 + len(systems):
        sys_to_col = {s: idx for idx, s in enumerate(systems)}
        clk = np.zeros(len(systems), dtype=np.float64)
        for o in active_obs:
            sp = _sagnac_sat_pos(o, p, sat_frame)
            clk[sys_to_col[o.sys]] = o.pseudorange_m - (
                float(np.linalg.norm(sp - p)) - o.sat_clock_bias_m + o.iono_m + o.tropo_m
            )
        n_state = 3 + len(systems)
        prior_info = np.zeros((n_state, n_state), dtype=np.float64)
        prior_info[:3, :3] = np.eye(3) / (25.0**2)
        for _ in range(4):
            rows_h: list[FloatArray] = []
            res: list[float] = []
            wts: list[float] = []
            for o in active_obs:
                sp = _sagnac_sat_pos(o, p, sat_frame)
                diff = sp - p
                rng = float(np.linalg.norm(diff))
                if rng < 1e-6:
                    continue
                u = diff / rng
                c_idx = sys_to_col[o.sys]
                pred = rng + clk[c_idx] - o.sat_clock_bias_m + o.iono_m + o.tropo_m
                r = o.pseudorange_m - pred
                sig = max(o.sigma_pr_m, 0.5)
                hub = min(1.0, 5.0 / max(abs(r) / sig, 1e-6))
                row = np.zeros(n_state, dtype=np.float64)
                row[:3] = -u
                row[3 + c_idx] = 1.0
                rows_h.append(row)
                res.append(r)
                wts.append(hub / (sig * sig))
            if len(rows_h) < n_state:
                break
            H = np.vstack(rows_h)
            r_vec = np.asarray(res, dtype=np.float64)
            w_vec = np.asarray(wts, dtype=np.float64)
            lhs = (H.T * w_vec) @ H + prior_info + 1e-6 * np.eye(n_state)
            rhs = (H.T * w_vec) @ r_vec + prior_info[:n_state, :3] @ (p_prior_ecef - p)
            try:
                dx = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                break
            step_p = np.clip(dx[:3], -50.0, 50.0)
            p = p + step_p
            clk = clk + dx[3:]
            if float(np.linalg.norm(step_p)) < 1e-3:
                break

    dop_obs = [o for o in active_obs if o.range_rate_mps is not None]
    if len(dop_obs) >= 4:
        rows_v: list[FloatArray] = []
        res_v: list[float] = []
        wts_v: list[float] = []
        for o in dop_obs:
            assert o.range_rate_mps is not None
            sp = _sagnac_sat_pos(o, p, sat_frame)
            diff = sp - p
            rng = float(np.linalg.norm(diff))
            if rng < 1e-6:
                continue
            u = diff / rng
            srr = _sagnac_range_rate_mps(sp, o.sat_vel_ecef_mps, p, v)
            pred_rr = float(u @ (o.sat_vel_ecef_mps - v)) + srr - o.sat_clock_drift_mps
            row_v = np.array([-u[0], -u[1], -u[2], 1.0], dtype=np.float64)
            sig_rr = max(o.sigma_rr_mps, 0.05)
            rows_v.append(row_v)
            res_v.append(o.range_rate_mps - pred_rr)
            wts_v.append(1.0 / (sig_rr * sig_rr))
        if len(rows_v) >= 4:
            Hv = np.vstack(rows_v)
            rv = np.asarray(res_v, dtype=np.float64)
            wv = np.asarray(wts_v, dtype=np.float64)
            prior_v = np.diag([1.0 / 25.0, 1.0 / 25.0, 1.0 / 25.0, 1e-6])
            try:
                dv = np.linalg.solve((Hv.T * wv) @ Hv + prior_v, (Hv.T * wv) @ rv)
                v = v + np.clip(dv[:3], -15.0, 15.0)
            except np.linalg.LinAlgError:
                pass
    return p, v


@dataclass
class FeatureDataset:
    """Exported per-observation M05 feature dataset with GT labels and split metadata."""

    X: Float32Array
    r_gt_m: FloatArray
    abs_r_gt_m: FloatArray
    sigma_floor_m: FloatArray
    el_rad: FloatArray
    az_rad: FloatArray
    is_fault_label: NDArray[np.int8]
    is_attacked: NDArray[np.int8]
    injected_bias_m: FloatArray
    timestamp_s: FloatArray
    t_rel_s: FloatArray
    epoch_idx: NDArray[np.int32]
    sys_id: NDArray[np.int32]
    prn: NDArray[np.int32]
    split: NDArray[np.str_]
    scenario: NDArray[np.str_]
    clock_reset_detected: NDArray[np.int8]
    anchor_count: NDArray[np.int32]
    cn0_p95_open_sky_dbhz: float
    feature_mean: Float32Array
    feature_std: Float32Array

    def to_schema_dict(
        self,
        *,
        dataset_files: dict[str, str] | None = None,
        geofence_audit: GeofenceAuditResult | None = None,
    ) -> dict[str, Any]:
        """Build the canonical ``m05_feature_schema.json`` dictionary."""
        split_counts: dict[str, int] = {}
        for s in sorted({str(x) for x in self.split.tolist()}):
            split_counts[s] = int(np.sum(self.split == s))
        scenario_counts: dict[str, int] = {}
        for sc in sorted({str(x) for x in self.scenario.tolist()}):
            scenario_counts[sc] = int(np.sum(self.scenario == sc))

        schema: dict[str, Any] = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "feature_dim": len(FEATURE_NAMES),
            "dtype": "float32",
            "feature_names": list(FEATURE_NAMES),
            "units": {k: FEATURE_UNITS[k] for k in FEATURE_NAMES},
            "clip_bounds": {k: list(FEATURE_CLIP_BOUNDS[k]) for k in FEATURE_NAMES},
            "cn0_p95_open_sky_dbhz": float(self.cn0_p95_open_sky_dbhz),
            "normalization": {
                "computed_on_split": "train",
                "mean": [float(v) for v in self.feature_mean.tolist()],
                "std": [float(v) for v in self.feature_std.tolist()],
            },
            "target_columns": [
                "r_gt_m",
                "abs_r_gt_m",
                "sigma_floor_m",
                "el_rad",
                "az_rad",
                "is_fault_label",
                "is_attacked",
                "injected_bias_m",
            ],
            "num_rows": int(self.X.shape[0]),
            "split_counts": split_counts,
            "scenario_counts": scenario_counts,
            "dataset_files": dataset_files or {},
        }
        if geofence_audit is not None:
            schema["geofence_audit"] = {
                "passed": geofence_audit.passed,
                "buffer_m": geofence_audit.buffer_m,
                "min_distance_m": geofence_audit.min_distance_m,
                "violations": list(geofence_audit.violations),
                "pair_distances_m": dict(geofence_audit.pair_distances_m),
            }
        return schema

    def save_npz(self, path: str | Path) -> Path:
        """Save all dataset arrays to a deterministic ``.npz`` archive."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            X=self.X,
            r_gt_m=self.r_gt_m,
            abs_r_gt_m=self.abs_r_gt_m,
            sigma_floor_m=self.sigma_floor_m,
            el_rad=self.el_rad,
            az_rad=self.az_rad,
            is_fault_label=self.is_fault_label,
            is_attacked=self.is_attacked,
            injected_bias_m=self.injected_bias_m,
            timestamp_s=self.timestamp_s,
            t_rel_s=self.t_rel_s,
            epoch_idx=self.epoch_idx,
            sys_id=self.sys_id,
            prn=self.prn,
            split=self.split,
            scenario=self.scenario,
            clock_reset_detected=self.clock_reset_detected,
            anchor_count=self.anchor_count,
            feature_names=np.asarray(FEATURE_NAMES),
            cn0_p95_open_sky_dbhz=np.asarray([self.cn0_p95_open_sky_dbhz], dtype=np.float64),
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
        )
        return out

    def save_csv(self, path: str | Path) -> Path:
        """Save per-observation rows to a tabular CSV file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        header = [
            *FEATURE_NAMES,
            "r_gt_m",
            "abs_r_gt_m",
            "sigma_floor_m",
            "el_rad",
            "az_rad",
            "is_fault_label",
            "is_attacked",
            "injected_bias_m",
            "timestamp_s",
            "t_rel_s",
            "epoch_idx",
            "sys_id",
            "prn",
            "split",
            "scenario",
            "clock_reset_detected",
            "anchor_count",
        ]
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for i in range(self.X.shape[0]):
                writer.writerow(
                    [
                        *(f"{float(self.X[i, j]):.6f}" for j in range(self.X.shape[1])),
                        f"{float(self.r_gt_m[i]):.6f}",
                        f"{float(self.abs_r_gt_m[i]):.6f}",
                        f"{float(self.sigma_floor_m[i]):.6f}",
                        f"{float(self.el_rad[i]):.6f}",
                        f"{float(self.az_rad[i]):.6f}",
                        int(self.is_fault_label[i]),
                        int(self.is_attacked[i]),
                        f"{float(self.injected_bias_m[i]):.6f}",
                        f"{float(self.timestamp_s[i]):.6f}",
                        f"{float(self.t_rel_s[i]):.6f}",
                        int(self.epoch_idx[i]),
                        int(self.sys_id[i]),
                        int(self.prn[i]),
                        str(self.split[i]),
                        str(self.scenario[i]),
                        int(self.clock_reset_detected[i]),
                        int(self.anchor_count[i]),
                    ]
                )
        return out

    def save_parquet_if_available(self, path: str | Path) -> Path | None:
        """Write Apache Parquet if ``pyarrow`` is installed; otherwise return ``None``."""
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError:
            return None
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols: dict[str, Any] = {name: self.X[:, j] for j, name in enumerate(FEATURE_NAMES)}
        cols.update(
            {
                "r_gt_m": self.r_gt_m,
                "abs_r_gt_m": self.abs_r_gt_m,
                "sigma_floor_m": self.sigma_floor_m,
                "el_rad": self.el_rad,
                "az_rad": self.az_rad,
                "is_fault_label": self.is_fault_label,
                "is_attacked": self.is_attacked,
                "injected_bias_m": self.injected_bias_m,
                "timestamp_s": self.timestamp_s,
                "t_rel_s": self.t_rel_s,
                "epoch_idx": self.epoch_idx,
                "sys_id": self.sys_id,
                "prn": self.prn,
                "split": self.split.tolist(),
                "scenario": self.scenario.tolist(),
                "clock_reset_detected": self.clock_reset_detected,
                "anchor_count": self.anchor_count,
            }
        )
        pq.write_table(pa.table(cols), out)
        return out

    def save_schema_json(
        self,
        path: str | Path,
        *,
        dataset_files: dict[str, str] | None = None,
        geofence_audit: GeofenceAuditResult | None = None,
    ) -> Path:
        """Write ``m05_feature_schema.json`` deterministically."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_schema_dict(dataset_files=dataset_files, geofence_audit=geofence_audit)
        out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return out


def trajectory_enu_to_latlon_deg(pos_enu_m: FloatArray, origin_ecef_m: FloatArray) -> FloatArray:
    """Convert an ``(N, 3)`` ENU trajectory to ``(N, 2)`` geodetic ``(lat_deg, lon_deg)``."""
    ecef = enu_to_ecef(pos_enu_m, origin_ecef_m)
    out = np.empty((ecef.shape[0], 2), dtype=np.float64)
    for i in range(ecef.shape[0]):
        lat_rad, lon_rad, _ = ecef_to_lla(ecef[i])
        out[i, 0] = math.degrees(lat_rad)
        out[i, 1] = math.degrees(lon_rad)
    return out


def compute_feature_normalization(
    X: Float32Array, split: NDArray[np.str_]
) -> tuple[Float32Array, Float32Array]:
    """Compute float32 feature mean and std strictly on ``split == 'train'`` rows."""
    train_mask = split == "train"
    src = X[train_mask] if np.any(train_mask) else X
    if src.shape[0] == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32), np.ones(
            len(FEATURE_NAMES), dtype=np.float32
        )
    mean = np.mean(src.astype(np.float64), axis=0)
    std = np.std(src.astype(np.float64), axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _interpolate_gt_pose(
    t_s: float, gt_t: FloatArray, gt_pos_enu: FloatArray, gt_quat_xyzw: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Linearly interpolate GT ENU position and pick nearest GT quaternion."""
    pos = np.array(
        [
            float(np.interp(t_s, gt_t, gt_pos_enu[:, 0])),
            float(np.interp(t_s, gt_t, gt_pos_enu[:, 1])),
            float(np.interp(t_s, gt_t, gt_pos_enu[:, 2])),
        ],
        dtype=np.float64,
    )
    idx = int(np.argmin(np.abs(gt_t - t_s)))
    return pos, _quat_xyzw_to_rot(gt_quat_xyzw[idx])


def extract_trace_features(
    trace: ParsedTrace,
    gt_t_s: FloatArray,
    gt_pos_enu_m: FloatArray,
    gt_quat_xyzw: FloatArray,
    *,
    temporal_splits: dict[str, Any] | None = None,
    scenario: str = "clean",
    cn0_p95_open_sky_dbhz: float | None = None,
    clean_clock_ref: dict[tuple[int, int], float] | None = None,
    clean_pr_ref: dict[tuple[int, int, int, int], float] | None = None,
    keep_splits: set[str] | None = None,
    fault_sigma_mult: float = 4.0,
    fault_min_abs_m: float = 6.0,
    fault_injected_bias_m: float = 3.0,
) -> tuple[FeatureDataset, dict[tuple[int, int], float], dict[tuple[int, int, int, int], float]]:
    """Extract online float32 features and GT anchor-clock labels from a parsed trace.

    Returns ``(dataset, gt_clock_by_epoch_sys, pr_by_epoch_sat)`` so clean runs
    can pass their exact GT receiver clock and unattacked pseudoranges to
    synthetic attack traces without single-anchor spoofing absorption.
    """
    t0 = trace.epochs[0].timestamp_s
    lat0, lon0, _ = ecef_to_lla(trace.origin_ecef_m)
    r_ne = rot_enu_to_ecef(lat0, lon0)

    # Compute receiver open-sky C/N0 P95 strictly on train split if not provided.
    if cn0_p95_open_sky_dbhz is None:
        tr_cn0: list[float] = []
        tr_el: list[float] = []
        all_cn0: list[float] = []
        all_el: list[float] = []
        for ep in trace.epochs:
            sp_name = (
                assign_temporal_split(ep.timestamp_s - t0, temporal_splits)
                if temporal_splits is not None
                else "train"
            )
            for o in ep.obs:
                if o.excluded or not math.isfinite(o.pseudorange_m):
                    continue
                all_cn0.append(o.cn0_dbhz)
                all_el.append(o.elevation_rad)
                if sp_name == "train":
                    tr_cn0.append(o.cn0_dbhz)
                    tr_el.append(o.elevation_rad)
        use_cn0 = tr_cn0 if tr_cn0 else all_cn0
        use_el = tr_el if tr_el else all_el
        cn0_p95 = compute_open_sky_cn0_p95(
            np.asarray(use_cn0, dtype=np.float64), np.asarray(use_el, dtype=np.float64)
        )
    else:
        cn0_p95 = float(cn0_p95_open_sky_dbhz)

    # Initialize causal online prior state (ZERO GT leakage into features).
    r_bn0 = _quat_xyzw_to_rot(trace.init_quat_xyzw)
    p_est_ecef = trace.origin_ecef_m + r_ne @ (
        trace.init_pos_enu_m + r_bn0 @ trace.lever_arm_body_m
    )
    v_est_ecef = r_ne @ trace.init_vel_enu_mps
    prev_t_s: float | None = None
    prev_pr_by_sat: dict[tuple[int, int, int], float] = {}
    lock_counts: dict[tuple[int, int, int], int] = {}

    gt_clock_out: dict[tuple[int, int], float] = {}
    pr_out: dict[tuple[int, int, int, int], float] = {}

    rows_X: list[list[float]] = []
    rows_r_gt: list[float] = []
    rows_sig_fl: list[float] = []
    rows_el: list[float] = []
    rows_az: list[float] = []
    rows_fault: list[int] = []
    rows_attacked: list[int] = []
    rows_inj_bias: list[float] = []
    rows_ts: list[float] = []
    rows_trel: list[float] = []
    rows_ep: list[int] = []
    rows_sys: list[int] = []
    rows_prn: list[int] = []
    rows_split: list[str] = []
    rows_scen: list[str] = []
    rows_clk_rst: list[int] = []
    rows_anc_cnt: list[int] = []

    for ep_idx, ep in enumerate(trace.epochs):
        t_rel = ep.timestamp_s - t0
        split_name = (
            assign_temporal_split(t_rel, temporal_splits)
            if temporal_splits is not None
            else "train"
        )
        active_obs = [o for o in ep.obs if (not o.excluded) and math.isfinite(o.pseudorange_m)]
        curr_pr_map = {(o.sys, o.prn, o.signal): o.pseudorange_m for o in active_obs}
        clk_reset, _ = detect_clock_reset(prev_pr_by_sat, curr_pr_map)

        # Update consecutive lock count per SatKey.
        active_keys = set(curr_pr_map.keys())
        new_locks: dict[tuple[int, int, int], int] = {}
        for k in active_keys:
            new_locks[k] = lock_counts.get(k, 0) + 1
        lock_counts = new_locks

        # Propagate causal prior state to current epoch before factor insertion.
        if prev_t_s is not None:
            dt = max(0.0, min(ep.timestamp_s - prev_t_s, 5.0))
            p_prior_ecef = p_est_ecef + v_est_ecef * dt
            v_prior_ecef = v_est_ecef.copy()
        else:
            p_prior_ecef = p_est_ecef.copy()
            v_prior_ecef = v_est_ecef.copy()

        # Online prior innovations (clock-median-centered, 1 ms jump invariant).
        raw_pr_by_sys: dict[int, list[float]] = {}
        raw_pr_vals: list[float] = []
        raw_dop_vals: list[float | None] = []
        for o in active_obs:
            sp_pr = _sagnac_sat_pos(o, p_prior_ecef, trace.sat_frame)
            diff_pr = sp_pr - p_prior_ecef
            rng_pr = float(np.linalg.norm(diff_pr))
            raw_pr = o.pseudorange_m - (rng_pr - o.sat_clock_bias_m + o.iono_m + o.tropo_m)
            raw_pr_vals.append(raw_pr)
            raw_pr_by_sys.setdefault(o.sys, []).append(raw_pr)

            if o.range_rate_mps is not None and rng_pr > 1e-6:
                u_pr = diff_pr / rng_pr
                srr = _sagnac_range_rate_mps(sp_pr, o.sat_vel_ecef_mps, p_prior_ecef, v_prior_ecef)
                raw_d = o.range_rate_mps - (
                    float(u_pr @ (o.sat_vel_ecef_mps - v_prior_ecef)) + srr - o.sat_clock_drift_mps
                )
                raw_dop_vals.append(raw_d)
            else:
                raw_dop_vals.append(None)

        med_pr_by_sys = {
            s: float(np.median(np.asarray(vals, dtype=np.float64)))
            for s, vals in raw_pr_by_sys.items()
        }
        finite_dops = [d for d in raw_dop_vals if d is not None]
        med_dop = (
            float(np.median(np.asarray(finite_dops, dtype=np.float64))) if finite_dops else 0.0
        )

        # Ground-truth antenna ECEF position & per-constellation anchor clock offset.
        gt_pos_enu, gt_r_bn = _interpolate_gt_pose(
            ep.timestamp_s, gt_t_s, gt_pos_enu_m, gt_quat_xyzw
        )
        p_gt_ecef = trace.origin_ecef_m + r_ne @ (gt_pos_enu + gt_r_bn @ trace.lever_arm_body_m)

        gt_y_by_sys: dict[int, list[int]] = {}
        gt_y_all: list[float] = []
        for idx_o, o in enumerate(active_obs):
            sp_gt = _sagnac_sat_pos(o, p_gt_ecef, trace.sat_frame)
            geom_gt = (
                float(np.linalg.norm(sp_gt - p_gt_ecef)) - o.sat_clock_bias_m + o.iono_m + o.tropo_m
            )
            gt_y_all.append(o.pseudorange_m - geom_gt)
            gt_y_by_sys.setdefault(o.sys, []).append(idx_o)
            pr_out[(ep_idx, o.sys, o.prn, o.signal)] = o.pseudorange_m

        r_gt_epoch = np.zeros(len(active_obs), dtype=np.float64)
        anc_count_by_sys: dict[int, int] = {}
        for s_id, idxs in gt_y_by_sys.items():
            ys = np.asarray([gt_y_all[i] for i in idxs], dtype=np.float64)
            els = np.asarray([active_obs[i].elevation_rad for i in idxs], dtype=np.float64)
            cn0s = np.asarray([active_obs[i].cn0_dbhz for i in idxs], dtype=np.float64)
            anc_res = estimate_anchor_clock_offset(ys, els, cn0s)
            anc_count_by_sys[s_id] = anc_res.num_anchors
            if clean_clock_ref is not None and (ep_idx, s_id) in clean_clock_ref:
                clk_use = clean_clock_ref[(ep_idx, s_id)]
                r_sys = ys - clk_use
            else:
                clk_use = anc_res.clock_offset_m
                r_sys = anc_res.residuals_m
            gt_clock_out[(ep_idx, s_id)] = float(clk_use)
            for local_j, global_i in enumerate(idxs):
                r_gt_epoch[global_i] = float(r_sys[local_j])

        # Record rows if split is requested.
        n_sats_f = float(len(active_obs))
        if keep_splits is None or split_name in keep_splits:
            for idx_o, o in enumerate(active_obs):
                el_deg = float(np.clip(math.degrees(o.elevation_rad), 0.0, 90.0))
                sin_el = float(
                    math.sin(min(max(o.elevation_rad, math.radians(5.0)), 0.5 * math.pi))
                )
                cn0_tilde = float(np.clip(o.cn0_dbhz - cn0_p95, -40.0, 20.0))
                pr_innov = float(np.clip(raw_pr_vals[idx_o] - med_pr_by_sys[o.sys], -200.0, 200.0))
                abs_pr_innov = abs(pr_innov)
                raw_d_i = raw_dop_vals[idx_o]
                dop_innov = (
                    float(np.clip(raw_d_i - med_dop, -50.0, 50.0)) if raw_d_i is not None else 0.0
                )
                abs_dop_innov = abs(dop_innov)
                lk = float(min(lock_counts[(o.sys, o.prn, o.signal)], 60))

                sig_fl = float(elevation_sigma_floor(np.array([o.elevation_rad]))[0])
                r_gt = float(r_gt_epoch[idx_o])
                inj_bias = 0.0
                is_att = 0
                if clean_pr_ref is not None:
                    base_pr = clean_pr_ref.get((ep_idx, o.sys, o.prn, o.signal))
                    if base_pr is not None:
                        inj_bias = o.pseudorange_m - base_pr
                        if abs(inj_bias) > 1e-3:
                            is_att = 1
                is_fault = int(
                    (abs(r_gt) > max(fault_sigma_mult * sig_fl, fault_min_abs_m))
                    or (abs(inj_bias) >= fault_injected_bias_m)
                )

                rows_X.append(
                    [
                        el_deg,
                        sin_el,
                        cn0_tilde,
                        pr_innov,
                        abs_pr_innov,
                        dop_innov,
                        abs_dop_innov,
                        lk,
                        float(o.sys),
                        n_sats_f,
                    ]
                )
                rows_r_gt.append(r_gt)
                rows_sig_fl.append(sig_fl)
                rows_el.append(o.elevation_rad)
                rows_az.append(o.azimuth_rad)
                rows_fault.append(is_fault)
                rows_attacked.append(is_att)
                rows_inj_bias.append(inj_bias)
                rows_ts.append(ep.timestamp_s)
                rows_trel.append(t_rel)
                rows_ep.append(ep_idx)
                rows_sys.append(o.sys)
                rows_prn.append(o.prn)
                rows_split.append(split_name)
                rows_scen.append(scenario)
                rows_clk_rst.append(1 if clk_reset else 0)
                rows_anc_cnt.append(anc_count_by_sys[o.sys])

        # Advance causal online state estimator for next epoch.
        p_est_ecef, v_est_ecef = _causal_wls_update(
            active_obs, p_prior_ecef, v_prior_ecef, trace.sat_frame
        )
        prev_t_s = ep.timestamp_s
        prev_pr_by_sat = curr_pr_map

    X_arr = np.asarray(rows_X, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))
    r_gt_arr = np.asarray(rows_r_gt, dtype=np.float64)
    split_arr = np.asarray(rows_split, dtype=str)
    mean_f32, std_f32 = compute_feature_normalization(X_arr, split_arr)
    ds = FeatureDataset(
        X=X_arr,
        r_gt_m=r_gt_arr,
        abs_r_gt_m=np.abs(r_gt_arr),
        sigma_floor_m=np.asarray(rows_sig_fl, dtype=np.float64),
        el_rad=np.asarray(rows_el, dtype=np.float64),
        az_rad=np.asarray(rows_az, dtype=np.float64),
        is_fault_label=np.asarray(rows_fault, dtype=np.int8),
        is_attacked=np.asarray(rows_attacked, dtype=np.int8),
        injected_bias_m=np.asarray(rows_inj_bias, dtype=np.float64),
        timestamp_s=np.asarray(rows_ts, dtype=np.float64),
        t_rel_s=np.asarray(rows_trel, dtype=np.float64),
        epoch_idx=np.asarray(rows_ep, dtype=np.int32),
        sys_id=np.asarray(rows_sys, dtype=np.int32),
        prn=np.asarray(rows_prn, dtype=np.int32),
        split=split_arr,
        scenario=np.asarray(rows_scen, dtype=str),
        clock_reset_detected=np.asarray(rows_clk_rst, dtype=np.int8),
        anchor_count=np.asarray(rows_anc_cnt, dtype=np.int32),
        cn0_p95_open_sky_dbhz=cn0_p95,
        feature_mean=mean_f32,
        feature_std=std_f32,
    )
    return ds, gt_clock_out, pr_out


def concat_feature_datasets(datasets: list[FeatureDataset]) -> FeatureDataset:
    """Concatenate multiple scenario ``FeatureDataset`` objects and recompute train stats."""
    if not datasets:
        raise ValueError("Cannot concatenate an empty list of FeatureDataset objects.")
    X = np.vstack([d.X for d in datasets]).astype(np.float32)
    r_gt = np.concatenate([d.r_gt_m for d in datasets])
    split = np.concatenate([d.split for d in datasets])
    mean_f32, std_f32 = compute_feature_normalization(X, split)
    return FeatureDataset(
        X=X,
        r_gt_m=r_gt,
        abs_r_gt_m=np.abs(r_gt),
        sigma_floor_m=np.concatenate([d.sigma_floor_m for d in datasets]),
        el_rad=np.concatenate([d.el_rad for d in datasets]),
        az_rad=np.concatenate([d.az_rad for d in datasets]),
        is_fault_label=np.concatenate([d.is_fault_label for d in datasets]),
        is_attacked=np.concatenate([d.is_attacked for d in datasets]),
        injected_bias_m=np.concatenate([d.injected_bias_m for d in datasets]),
        timestamp_s=np.concatenate([d.timestamp_s for d in datasets]),
        t_rel_s=np.concatenate([d.t_rel_s for d in datasets]),
        epoch_idx=np.concatenate([d.epoch_idx for d in datasets]),
        sys_id=np.concatenate([d.sys_id for d in datasets]),
        prn=np.concatenate([d.prn for d in datasets]),
        split=split,
        scenario=np.concatenate([d.scenario for d in datasets]),
        clock_reset_detected=np.concatenate([d.clock_reset_detected for d in datasets]),
        anchor_count=np.concatenate([d.anchor_count for d in datasets]),
        cn0_p95_open_sky_dbhz=datasets[0].cn0_p95_open_sky_dbhz,
        feature_mean=mean_f32,
        feature_std=std_f32,
    )
